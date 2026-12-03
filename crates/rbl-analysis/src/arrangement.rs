//! Musical arrangement detection for DJ hot cues (pads A–H).
//!
//! Reads a track's beat grid and 3-band energy profile (from existing rekordbox
//! ANLZ waveforms like `PWV6`/`PWV7`/`PWV4`/`PWV3` or freshly computed
//! waveforms) and locates up to eight phrase-aligned arrangement landmarks:
//! `Intro`, `Bass`, `Break`, `Build`, `Fake`, `Drop`, `Drop B`, `Break 2`,
//! `Drop 2`, `Drop 2B`, `Bridge`, `Outro`, etc.
//!
//! Every cue is snapped to a downbeat (beat 1 of a bar) so it is immediately
//! mixable on a CDJ.

/// One beat from a beat grid, stripped down to what arrangement detection needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrangementBeat {
    /// 1..=4, where 1 is the downbeat.
    pub beat_number: u16,
    /// Milliseconds from track start.
    pub time_ms: u32,
}

/// One 3-band energy sample across the track, normalized to `0.0..=1.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BandFrame {
    pub low: f32,
    pub mid: f32,
    pub high: f32,
}

/// One auto-detected arrangement cue point ready to preview or write to pads A–H.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrangementCue {
    /// Position in milliseconds, snapped to a downbeat.
    pub position_ms: u32,
    /// Human-readable DJ arrangement label (e.g. `"Intro"`, `"Drop"`, `"Fake"`).
    pub label: String,
    /// Rekordbox hot-cue `ColorTableIndex` for visual recognition on CDJs.
    pub color_index: u8,
}

// Rekordbox desktop hot-cue palette indices (matching `CueColorMenu.tsx`).
const COLOR_INTRO: u8 = 9; // #00E0FF Cyan
const COLOR_BASS: u8 = 56; // #B432FF Purple
const COLOR_BREAK: u8 = 3; // #508CFF Blue
const COLOR_BUILD: u8 = 32; // #C3AF04 Yellow
const COLOR_FAKE: u8 = 49; // #DE44CF Magenta
const COLOR_DROP: u8 = 41; // #E02823 Red
const COLOR_DROP_B: u8 = 38; // #E0641B Orange
const COLOR_BRIDGE: u8 = 15; // #19A08C Teal
const COLOR_OUTRO: u8 = 22; // #28E214 Green

/// Maximum hot cues generated (pads A–H on a CDJ).
const TARGET_CUES: usize = 8;

/// Converts a `PWV6` or `PWV7` 3-band byte slice (3 bytes per column: low, mid,
/// high, each `0..=127` or `0..=31`) into normalized [`BandFrame`]s.
#[must_use]
pub fn frames_from_bands(bytes: &[u8]) -> Vec<BandFrame> {
    let max_val = bytes.iter().copied().max().unwrap_or(1).max(1);
    let scale = 1.0 / f32::from(max_val);
    bytes
        .chunks_exact(3)
        .map(|c| BandFrame {
            low: f32::from(c[0]) * scale,
            mid: f32::from(c[1]) * scale,
            high: f32::from(c[2]) * scale,
        })
        .collect()
}

/// Converts a `PWV4` 6-byte colour overview into approximate 3-band frames.
///
/// `PWV4` stores 6 bytes per column; bytes 3..6 carry the RGB heights (red ≈
/// low, green ≈ mid, blue ≈ high).
#[must_use]
pub fn frames_from_pwv4(bytes: &[u8]) -> Vec<BandFrame> {
    let mut frames = Vec::with_capacity(bytes.len() / 6);
    for c in bytes.chunks_exact(6) {
        frames.push(BandFrame {
            low: f32::from(c[3]) / 255.0,
            mid: f32::from(c[4]) / 255.0,
            high: f32::from(c[5]) / 255.0,
        });
    }
    normalize_raw_frames(&mut frames);
    frames
}

/// Converts a `PWV5` 2-byte colour detail waveform into approximate 3-band
/// frames (bits 15..13 red, 12..10 green, 9..7 blue, 6..2 height).
#[must_use]
pub fn frames_from_pwv5(bytes: &[u8]) -> Vec<BandFrame> {
    let mut frames = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks_exact(2) {
        let word = u16::from_be_bytes([c[0], c[1]]);
        let r = f32::from((word >> 13) & 0x7) / 7.0;
        let g = f32::from((word >> 10) & 0x7) / 7.0;
        let b = f32::from((word >> 7) & 0x7) / 7.0;
        let h = f32::from((word >> 2) & 0x1F) / 31.0;
        frames.push(BandFrame {
            low: h * (0.4 + 0.6 * r),
            mid: h * (0.4 + 0.6 * g),
            high: h * (0.4 + 0.6 * b),
        });
    }
    normalize_raw_frames(&mut frames);
    frames
}

/// Converts a mono waveform (`PWV3` or `PWAV`, 1 byte per column, low 5 bits =
/// height) into uniform 3-band frames.
#[must_use]
pub fn frames_from_mono(bytes: &[u8]) -> Vec<BandFrame> {
    bytes
        .iter()
        .map(|&b| {
            let h = f32::from(b & 0x1F) / 31.0;
            BandFrame { low: h, mid: h, high: h }
        })
        .collect()
}

/// Band frames per second measured from audio by [`AudioBands`].
const AUDIO_FRAMES_PER_SEC: u32 = 50;

/// Measures bass, mid and high RMS energy straight from decoded PCM, 50 frames
/// a second, so section changes land on the exact bar the audio changes in.
/// Waveform previews (`PWV6` is 1,200 smoothed columns for the whole track)
/// blur and delay a change by up to a bar.
///
/// Fed in chunks so a long mix is never held in memory whole.
pub struct AudioBands {
    rate: u32,
    hop: usize,
    // Fourth-order Butterworth splits: kick/bass under 150 Hz, highs over 4 kHz.
    low: [crate::waveform::OverviewFilter; 2],
    mid: [crate::waveform::OverviewFilter; 3],
    high: [crate::waveform::OverviewFilter; 2],
    sums: [f64; 3],
    filled: usize,
    samples: u64,
    frames: Vec<BandFrame>,
}

impl AudioBands {
    #[must_use]
    pub fn new(rate: u32) -> Self {
        use crate::waveform::OverviewFilter as F;
        Self {
            rate,
            hop: (rate / AUDIO_FRAMES_PER_SEC).max(1) as usize,
            low: [F::new(rate, 150.0, false), F::new(rate, 150.0, false)],
            mid: [F::new(rate, 150.0, true), F::new(rate, 150.0, true), F::new(rate, 4_000.0, false)],
            high: [F::new(rate, 4_000.0, true), F::new(rate, 4_000.0, true)],
            sums: [0.0; 3],
            filled: 0,
            samples: 0,
            frames: Vec::new(),
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        for &s in samples {
            let x = f64::from(s);
            let l = self.low.iter_mut().fold(x, |v, f| f.process(v));
            let m = self.mid.iter_mut().fold(x, |v, f| f.process(v));
            let h = self.high.iter_mut().fold(x, |v, f| f.process(v));
            self.sums[0] += l * l;
            self.sums[1] += m * m;
            self.sums[2] += h * h;
            self.filled += 1;
            if self.filled == self.hop {
                self.flush();
            }
        }
        self.samples += samples.len() as u64;
    }

    fn flush(&mut self) {
        let n = self.filled.max(1) as f64;
        let [l, m, h] = self.sums.map(|v| (v / n).sqrt() as f32);
        self.frames.push(BandFrame { low: l, mid: m, high: h });
        self.sums = [0.0; 3];
        self.filled = 0;
    }

    /// The frames and the audio's exact length in milliseconds. The frames
    /// cover exactly that length, as [`detect_arrangement_cues`] assumes.
    #[must_use]
    pub fn finish(mut self) -> (Vec<BandFrame>, u32) {
        if self.filled > 0 {
            self.flush();
        }
        let duration_ms = u32::try_from(self.samples * 1_000 / u64::from(self.rate.max(1))).unwrap_or(u32::MAX);
        normalize_raw_frames(&mut self.frames);
        (self.frames, duration_ms)
    }
}

fn normalize_raw_frames(frames: &mut [BandFrame]) {
    let mut max_v = 0.0_f32;
    for f in frames.iter() {
        max_v = max_v.max(f.low).max(f.mid).max(f.high);
    }
    if max_v > 1e-4 {
        let inv = 1.0 / max_v;
        for f in frames.iter_mut() {
            f.low = (f.low * inv).min(1.0);
            f.mid = (f.mid * inv).min(1.0);
            f.high = (f.high * inv).min(1.0);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BarFeature {
    start_ms: u32,
    low: f32,
    mid: f32,
    high: f32,
    total: f32,
}

#[derive(Debug, Clone)]
struct Candidate {
    bar: usize,
    position_ms: u32,
    label: String,
    color_index: u8,
    priority: u8,
    /// True for `Fake` cues that may sit 1–3 bars right before a Drop.
    tight_before_drop: bool,
}

#[derive(Debug, Clone, Copy)]
struct DropRegion {
    start_bar: usize,
    end_bar: usize,
}

/// Detects up to 8 arrangement-based DJ cue points for a track.
///
/// Works even when `beats` or `frames` are empty (synthesizing a grid from
/// `bpm_x100` or spacing cues evenly across `duration_ms` as a graceful
/// fallback), so every playable track receives 8 usable cue points.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn detect_arrangement_cues(
    frames: &[BandFrame],
    beats: &[ArrangementBeat],
    duration_ms: u32,
    bpm_x100: u32,
) -> Vec<ArrangementCue> {
    if duration_ms < 4_000 {
        return Vec::new();
    }

    let mut bar_starts = build_bar_starts(beats, duration_ms, bpm_x100);
    if bar_starts.is_empty() {
        return Vec::new();
    }
    let first_sound = first_sound_ms(frames, duration_ms);
    // rekordbox's grid can start a bar after the audio (tracks bounced from a
    // DAW at 0 ms), so extend it back to cover the first sound.
    if let (Some(sound), [a, b, ..]) = (first_sound, bar_starts.as_slice()) {
        let bar_ms = b - a;
        let mut prepend = Vec::new();
        let mut t = *a;
        while t > sound && t + bar_ms / 16 >= bar_ms {
            t = t.saturating_sub(bar_ms);
            prepend.push(t);
        }
        prepend.reverse();
        bar_starts.splice(0..0, prepend);
    }

    let bars = extract_bar_features(frames, &bar_starts, duration_ms);
    let n = bars.len();
    if n <= TARGET_CUES {
        return fallback_short_track(&bars);
    }

    // The Intro goes on the first downbeat at (or a 16th before) the first sound,
    // so a CDJ cued there starts on the transient, and after any pickup.
    let first_bar = match (first_sound, bar_starts.get(1).zip(bar_starts.first())) {
        (Some(sound), Some((b, a))) => bars.iter().position(|bar| bar.start_ms + (b - a) / 16 >= sound),
        _ => bars.iter().position(|b| b.total >= 0.04),
    }
    .unwrap_or(0)
    .min(n.saturating_sub(1));
    let last_audible = bars
        .iter()
        .rposition(|b| b.total >= 0.08)
        .unwrap_or(n - 1)
        .max(first_bar);

    let novelty = compute_novelty(&bars);
    let drops = find_drop_regions(&bars, first_bar, last_audible);

    let mut candidates: Vec<Candidate> = Vec::new();

    // 1. Intro
    candidates.push(Candidate {
        bar: first_bar,
        position_ms: bars[first_bar].start_ms,
        label: "Intro".into(),
        color_index: COLOR_INTRO,
        priority: 100,
        tight_before_drop: false,
    });

    // 2. Drops, Drop B, Fakeouts, Breaks, Bass, Bridge, Outro
    let first_drop = drops.first().copied();
    let second_drop = drops.get(1).copied();

    if let Some(d1) = first_drop {
        candidates.push(Candidate {
            bar: d1.start_bar,
            position_ms: bars[d1.start_bar].start_ms,
            label: "Drop".into(),
            color_index: COLOR_DROP,
            priority: 98,
            tight_before_drop: false,
        });

        // Fakeout immediately before Drop 1 (1..=6 bars before drop).
        if let Some(fake_bar) = find_fakeout(&bars, first_bar, d1.start_bar) {
            candidates.push(Candidate {
                bar: fake_bar,
                position_ms: bars[fake_bar].start_ms,
                label: "Fake".into(),
                color_index: COLOR_FAKE,
                priority: 82,
                tight_before_drop: true,
            });
        }

        // Break before Drop 1.
        let break1 = find_break_before(&bars, &novelty, first_bar, d1.start_bar);
        if let Some(b1) = break1 {
            candidates.push(Candidate {
                bar: b1,
                position_ms: bars[b1].start_ms,
                label: "Break".into(),
                color_index: COLOR_BREAK,
                priority: 88,
                tight_before_drop: false,
            });
        }

        // Bass entrance in the intro (before Break 1 or Drop 1).
        let bass_limit = break1.unwrap_or(d1.start_bar);
        if let Some(bass_bar) = find_bass_in(&bars, first_bar, bass_limit) {
            candidates.push(Candidate {
                bar: bass_bar,
                position_ms: bars[bass_bar].start_ms,
                label: "Bass".into(),
                color_index: COLOR_BASS,
                priority: 84,
                tight_before_drop: false,
            });
        }

        // Drop B (second phrase half of Drop 1).
        if let Some(db1) = find_drop_b(&bars, &novelty, d1) {
            candidates.push(Candidate {
                bar: db1,
                position_ms: bars[db1].start_ms,
                label: "Drop B".into(),
                color_index: COLOR_DROP_B,
                priority: 86,
                tight_before_drop: false,
            });
        }
    }

    if let Some(d2) = second_drop {
        candidates.push(Candidate {
            bar: d2.start_bar,
            position_ms: bars[d2.start_bar].start_ms,
            label: "Drop 2".into(),
            color_index: COLOR_DROP,
            priority: 95,
            tight_before_drop: false,
        });

        // Break 2 between Drop 1 and Drop 2.
        if let Some(d1) = first_drop {
            if let Some(b2) = find_break_between(&bars, &novelty, d1.end_bar, d2.start_bar) {
                candidates.push(Candidate {
                    bar: b2,
                    position_ms: bars[b2].start_ms,
                    label: "Break 2".into(),
                    color_index: COLOR_BREAK,
                    priority: 92,
                    tight_before_drop: false,
                });

                // Bridge inside a long breakdown between Drop 1 and Drop 2.
                if d2.start_bar.saturating_sub(b2) >= 20 {
                    if let Some(bridge_bar) = find_bridge(&bars, &novelty, b2 + 8, d2.start_bar.saturating_sub(4)) {
                        candidates.push(Candidate {
                            bar: bridge_bar,
                            position_ms: bars[bridge_bar].start_ms,
                            label: "Bridge".into(),
                            color_index: COLOR_BRIDGE,
                            priority: 74,
                            tight_before_drop: false,
                        });
                    }
                }
            }
        }

        // Fakeout before Drop 2.
        let search_from = first_drop.map_or(first_bar, |d1| d1.end_bar);
        if let Some(fake2) = find_fakeout(&bars, search_from, d2.start_bar) {
            candidates.push(Candidate {
                bar: fake2,
                position_ms: bars[fake2].start_ms,
                label: "Fake 2".into(),
                color_index: COLOR_FAKE,
                priority: 76,
                tight_before_drop: true,
            });
        }

        // Drop 2B.
        if let Some(db2) = find_drop_b(&bars, &novelty, d2) {
            candidates.push(Candidate {
                bar: db2,
                position_ms: bars[db2].start_ms,
                label: "Drop 2B".into(),
                color_index: COLOR_DROP_B,
                priority: 80,
                tight_before_drop: false,
            });
        }
    }

    // Outro (after the last drop, or final section of the track).
    let after_last_drop = second_drop
        .or(first_drop)
        .map_or(first_bar + (last_audible.saturating_sub(first_bar) * 3) / 4, |d| d.end_bar);
    if let Some(outro_bar) = find_outro(&bars, &novelty, after_last_drop, last_audible) {
        candidates.push(Candidate {
            bar: outro_bar,
            position_ms: bars[outro_bar].start_ms,
            label: "Outro".into(),
            color_index: COLOR_OUTRO,
            priority: 94,
            tight_before_drop: false,
        });
    }

    // Producers cut the low end for the last 1-2 bars of a phrase before a
    // break or outro (from a drop, or from the intro into the first break).
    // A 1-bar cut snaps to the next 4-bar line, a 2-bar cut to the next 8-bar line.
    // The section starts on the phrase line after that cut, so move the cue
    // there, counted in 4-bar steps from the first drop.
    if let Some(d1) = first_drop {
        let phrase = d1.start_bar % 4;
        for c in &mut candidates {
            if !(c.label.starts_with("Break") || c.label == "Outro") {
                continue;
            }
            let ahead = (phrase + 4 - c.bar % 4) % 4;
            // A 2-bar cut only ends a full 8-bar phrase; 2 bars before a
            // mid-phrase 4-bar line is a real section start (tested on 187 tracks).
            let full_phrase = ahead == 1 || (ahead == 2 && (c.bar + 2) % 8 == d1.start_bar % 8);
            if full_phrase && c.bar + ahead < n {
                c.bar += ahead;
            } else if ahead == 3 && c.bar > first_bar {
                // One bar past the line: the cut was heard late.
                c.bar -= 1;
            }
            c.position_ms = bars[c.bar].start_ms;
        }
    }

    // Deduplicate overlapping candidates (prefer higher priority).
    let mut selected = deduplicate_candidates(candidates);

    // Trim to at most 8 by priority if we found more than 8.
    if selected.len() > TARGET_CUES {
        selected.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.bar.cmp(&b.bar)));
        selected.truncate(TARGET_CUES);
    }
    selected.sort_by_key(|c| c.bar);

    // Fill up to exactly 8 cues by subdividing the largest musical gaps at
    // phrase boundaries with context-aware arrangement labels.
    fill_to_eight(&mut selected, &bars, &novelty, first_bar, last_audible, first_drop, second_drop);

    selected.sort_by_key(|c| c.position_ms);
    selected.truncate(TARGET_CUES);

    selected
        .into_iter()
        .map(|c| ArrangementCue {
            position_ms: c.position_ms,
            label: c.label,
            color_index: c.color_index,
        })
        .collect()
}

/// Builds bar downbeat timestamps in milliseconds.
/// When the audio first rises above 5% of its loudest frame, if it ever does.
fn first_sound_ms(frames: &[BandFrame], duration_ms: u32) -> Option<u32> {
    let level = |f: &BandFrame| f.low + f.mid + f.high;
    let peak = frames.iter().map(level).fold(0.0_f32, f32::max);
    if peak <= 0.0 {
        return None;
    }
    let i = frames.iter().position(|f| level(f) > peak * 0.05)?;
    u32::try_from(i as u64 * u64::from(duration_ms) / frames.len() as u64).ok()
}

fn build_bar_starts(beats: &[ArrangementBeat], duration_ms: u32, bpm_x100: u32) -> Vec<u32> {
    let mut downbeats: Vec<u32> = beats
        .iter()
        .filter(|b| b.beat_number == 1 && b.time_ms < duration_ms)
        .map(|b| b.time_ms)
        .collect();

    if downbeats.len() < 4 && beats.len() >= 16 {
        downbeats = beats
            .iter()
            .step_by(4)
            .filter(|b| b.time_ms < duration_ms)
            .map(|b| b.time_ms)
            .collect();
    }

    downbeats.sort_unstable();
    downbeats.dedup();

    if downbeats.len() >= 4 {
        return downbeats;
    }

    // Fallback: synthesize a 4-beat bar grid from the track BPM (or 128 BPM).
    let bpm = if (4_000..=25_000).contains(&bpm_x100) {
        f64::from(bpm_x100) / 100.0
    } else {
        128.0
    };
    let bar_ms = (240_000.0 / bpm).max(800.0);
    let mut starts = Vec::new();
    let mut t = 0.0_f64;
    while (t as u32) < duration_ms {
        starts.push(t.round() as u32);
        t += bar_ms;
    }
    starts
}

/// Computes normalized per-bar 3-band energy features.
fn extract_bar_features(
    frames: &[BandFrame],
    bar_starts: &[u32],
    duration_ms: u32,
) -> Vec<BarFeature> {
    let n_bars = bar_starts.len();
    let mut raw: Vec<BarFeature> = Vec::with_capacity(n_bars);

    if frames.is_empty() || duration_ms == 0 {
        for &start_ms in bar_starts {
            raw.push(BarFeature { start_ms, low: 0.5, mid: 0.5, high: 0.5, total: 0.5 });
        }
        return raw;
    }

    let n_frames = frames.len();
    let dur_f = f64::from(duration_ms);

    for i in 0..n_bars {
        let start_ms = bar_starts[i];
        let end_ms = bar_starts.get(i + 1).copied().unwrap_or(duration_ms).min(duration_ms);
        let f_start = ((f64::from(start_ms) / dur_f) * n_frames as f64).floor() as usize;
        let f_end = ((f64::from(end_ms) / dur_f) * n_frames as f64).ceil() as usize;
        let lo = f_start.min(n_frames.saturating_sub(1));
        let hi = f_end.clamp(lo + 1, n_frames);

        let mut sum_low = 0.0_f32;
        let mut sum_mid = 0.0_f32;
        let mut sum_high = 0.0_f32;
        let count = (hi - lo) as f32;
        for f in &frames[lo..hi] {
            sum_low += f.low;
            sum_mid += f.mid;
            sum_high += f.high;
        }
        let low = sum_low / count;
        let mid = sum_mid / count;
        let high = sum_high / count;
        let total = 0.48 * low + 0.34 * mid + 0.18 * high;
        raw.push(BarFeature { start_ms, low, mid, high, total });
    }

    // Normalize each channel by its 90th percentile so quiet and loud masters
    // share the same thresholds.
    let p90_low = percentile90(raw.iter().map(|b| b.low)).max(0.05);
    let p90_mid = percentile90(raw.iter().map(|b| b.mid)).max(0.05);
    let p90_high = percentile90(raw.iter().map(|b| b.high)).max(0.05);
    let p90_total = percentile90(raw.iter().map(|b| b.total)).max(0.05);

    for b in &mut raw {
        b.low = (b.low / p90_low).min(1.2);
        b.mid = (b.mid / p90_mid).min(1.2);
        b.high = (b.high / p90_high).min(1.2);
        b.total = (b.total / p90_total).min(1.2);
    }

    raw
}

fn percentile90(iter: impl Iterator<Item = f32>) -> f32 {
    let mut vals: Vec<f32> = iter.filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return 1.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((vals.len() as f32) * 0.90).floor() as usize;
    vals[idx.min(vals.len() - 1)]
}

/// Computes a bar-level structural novelty score comparing the 4 bars before
/// bar `i` with the 4 bars starting at bar `i`.
fn compute_novelty(bars: &[BarFeature]) -> Vec<f32> {
    let n = bars.len();
    let mut nov = vec![0.0_f32; n];
    let w = 4_usize;
    if n < w * 2 {
        return nov;
    }
    for i in w..=(n - w) {
        let prev = mean_bar(&bars[i - w..i]);
        let next = mean_bar(&bars[i..i + w]);
        let diff = (next.low - prev.low).abs() * 1.4
            + (next.mid - prev.mid).abs() * 1.0
            + (next.high - prev.high).abs() * 0.8
            + (next.total - prev.total).abs() * 1.2;
        // Slight preference for 4-bar and 8-bar phrase boundaries.
        let phrase_bonus = if i % 8 == 0 {
            1.15
        } else if i % 4 == 0 {
            1.06
        } else {
            1.0
        };
        nov[i] = diff * phrase_bonus;
    }
    nov
}

fn mean_bar(slice: &[BarFeature]) -> BarFeature {
    if slice.is_empty() {
        return BarFeature { start_ms: 0, low: 0.0, mid: 0.0, high: 0.0, total: 0.0 };
    }
    let inv = 1.0 / slice.len() as f32;
    let mut low = 0.0;
    let mut mid = 0.0;
    let mut high = 0.0;
    let mut total = 0.0;
    for b in slice {
        low += b.low;
        mid += b.mid;
        high += b.high;
        total += b.total;
    }
    BarFeature {
        start_ms: slice[0].start_ms,
        low: low * inv,
        mid: mid * inv,
        high: high * inv,
        total: total * inv,
    }
}

/// Finds primary high-energy drop regions (typically Drop 1 and Drop 2).
fn find_drop_regions(bars: &[BarFeature], first_bar: usize, last_audible: usize) -> Vec<DropRegion> {
    let n = bars.len();
    if last_audible <= first_bar + 8 {
        return Vec::new();
    }

    // Per bar, not a moving window: a forward window marks a drop's start
    // and end bars early, which is the bar-off error this is meant to avoid.
    let mut hot = vec![false; n];
    for i in first_bar..=last_audible {
        hot[i] = bars[i].total >= 0.74 && bars[i].low >= 0.66;
    }

    // Bridge fills/dips of up to 2 bars inside a drop.
    for i in (first_bar + 1)..last_audible {
        if !hot[i] && hot[i - 1] {
            if let Some(gap) = (1..=2).find(|&g| i + g <= last_audible && hot[i + g]) {
                hot[i..i + gap].fill(true);
            }
        }
    }

    // Collect contiguous regions.
    let min_drop_bars = if n >= 64 { 8 } else { 4 };
    let mut regions: Vec<DropRegion> = Vec::new();
    let mut i = first_bar;
    while i <= last_audible {
        if !hot[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i <= last_audible && hot[i] {
            i += 1;
        }
        let end = i;
        if end - start >= min_drop_bars {
            // Refine start bar to the sharpest low-energy jump near `start`.
            let refined_start = refine_drop_start(bars, start, first_bar);
            regions.push(DropRegion { start_bar: refined_start, end_bar: end });
        }
    }

    // Merge regions separated by fewer than 6 bars (likely one long drop with a short fill).
    let mut merged: Vec<DropRegion> = Vec::new();
    for r in regions {
        if let Some(last) = merged.last_mut() {
            if r.start_bar <= last.end_bar + 6 {
                last.end_bar = r.end_bar.max(last.end_bar);
                continue;
            }
        }
        merged.push(r);
    }

    // Avoid mistaking the very first intro bars (bar 0..4) for Drop 1 if there
    // are real drops later in the track.
    if merged.len() > 2 && merged[0].start_bar <= first_bar + 4 {
        merged.remove(0);
    }

    // Keep the top 2 most energetic/substantial drops in chronological order.
    if merged.len() > 2 {
        merged.sort_by(|a, b| {
            let sa = drop_score(bars, *a);
            let sb = drop_score(bars, *b);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        merged.truncate(2);
        merged.sort_by_key(|r| r.start_bar);
    }

    merged
}

fn refine_drop_start(bars: &[BarFeature], rough: usize, first_bar: usize) -> usize {
    let lo = rough.saturating_sub(3).max(first_bar + 1);
    let hi = (rough + 3).min(bars.len().saturating_sub(1));
    let mut best = rough;
    let mut best_jump = -1.0_f32;
    for b in lo..=hi {
        let prev_low = bars[b - 1].low;
        let curr_low = bars[b].low;
        let jump = (curr_low - prev_low) + 0.5 * (bars[b].total - bars[b - 1].total);
        if jump > best_jump {
            best_jump = jump;
            best = b;
        }
    }
    best
}

fn drop_score(bars: &[BarFeature], region: DropRegion) -> f32 {
    let len = (region.end_bar.saturating_sub(region.start_bar)) as f32;
    let m = mean_bar(&bars[region.start_bar..region.end_bar.min(bars.len())]);
    (m.total + m.low) * len.sqrt()
}

/// Detects a fakeout (false drop / pre-drop silence or dip) 1..=6 bars before a
/// Drop.
fn find_fakeout(bars: &[BarFeature], min_bar: usize, drop_start: usize) -> Option<usize> {
    if drop_start < min_bar + 4 {
        return None;
    }
    let window_start = drop_start.saturating_sub(6).max(min_bar + 2);
    // Look for a sharp drop-out right before the real drop (e.g. build peaks,
    // then 1–4 bars of sudden low-bass/silence fakeout, then Drop slams in).
    for b in window_start..drop_start {
        let prev = bars[b - 1];
        let curr = bars[b];
        let is_dip = prev.total >= 0.52
            && curr.low < 0.36
            && (prev.total - curr.total) >= 0.20;
        let is_false_hit = b + 2 <= drop_start
            && curr.low >= 0.58
            && curr.total >= 0.65
            && bars[b + 1].low < 0.38;
        if is_dip || is_false_hit {
            return Some(b);
        }
    }
    None
}

/// Finds the breakdown/buildup start before Drop 1.
fn find_break_before(
    bars: &[BarFeature],
    novelty: &[f32],
    first_bar: usize,
    drop_start: usize,
) -> Option<usize> {
    if drop_start < first_bar + 12 {
        return None;
    }
    let search_lo = first_bar + 4;
    let search_hi = drop_start.saturating_sub(4);
    if search_hi <= search_lo {
        return None;
    }

    // Prefer the start of a genuine low-energy breakdown valley before Drop 1.
    let mut best_bar = None;
    let mut best_score = 0.0_f32;
    for b in search_lo..=search_hi {
        let prev_low = mean_bar(&bars[b.saturating_sub(4)..b]).low;
        let next_low = mean_bar(&bars[b..(b + 4).min(drop_start)]).low;
        let low_drop = (prev_low - next_low).max(0.0);
        let score = low_drop * 1.8 + novelty[b] * 0.6;
        if low_drop >= 0.18 && score > best_score {
            best_score = score;
            best_bar = Some(b);
        }
    }
    if best_bar.is_some() {
        return best_bar;
    }

    // Otherwise, pick the strongest novelty boundary 8..24 bars before the drop.
    let ideal_lo = drop_start.saturating_sub(24).max(search_lo);
    let ideal_hi = drop_start.saturating_sub(8).max(ideal_lo).min(search_hi);
    (ideal_lo..=ideal_hi).max_by(|&a, &b| {
        novelty[a]
            .partial_cmp(&novelty[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Finds where the bassline/kick enters during the intro.
fn find_bass_in(bars: &[BarFeature], first_bar: usize, limit_bar: usize) -> Option<usize> {
    if limit_bar < first_bar + 8 {
        return None;
    }
    let intro_low = mean_bar(&bars[first_bar..(first_bar + 4).min(limit_bar)]).low;
    for b in (first_bar + 4)..limit_bar.saturating_sub(2) {
        let prev_low = mean_bar(&bars[b.saturating_sub(4)..b]).low;
        let next_low = mean_bar(&bars[b..(b + 4).min(limit_bar)]).low;
        if next_low >= 0.58 && (next_low - prev_low) >= 0.20 && (next_low - intro_low) >= 0.18 {
            // The 4-bar windows trip before the bass lands: take the bar it jumps on.
            let hi = (b + 4).min(limit_bar.saturating_sub(1));
            return (b.max(first_bar + 1)..=hi).max_by(|&x, &y| {
                let jx = bars[x].low - bars[x - 1].low;
                let jy = bars[y].low - bars[y - 1].low;
                jx.partial_cmp(&jy).unwrap_or(std::cmp::Ordering::Equal).then(y.cmp(&x))
            });
        }
    }
    None
}

/// Finds the second-half switch-up (`Drop B` / `Drop 2B`) inside a drop.
fn find_drop_b(bars: &[BarFeature], novelty: &[f32], drop: DropRegion) -> Option<usize> {
    let len = drop.end_bar.saturating_sub(drop.start_bar);
    if len < 12 {
        return None;
    }
    let target = if len >= 24 {
        drop.start_bar + 16
    } else {
        drop.start_bar + 8
    };
    let lo = (target.saturating_sub(2)).max(drop.start_bar + 6);
    let hi = (target + 2).min(drop.end_bar.saturating_sub(4));
    if hi < lo || hi >= bars.len() {
        return None;
    }
    // Prefer the phrase-aligned bar with the clearest mid/high shift.
    (lo..=hi).max_by(|&a, &b| {
        let sa = novelty[a] + if (a - drop.start_bar) % 8 == 0 { 0.25 } else { 0.0 };
        let sb = novelty[b] + if (b - drop.start_bar) % 8 == 0 { 0.25 } else { 0.0 };
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Finds the start of Break 2 between Drop 1 and Drop 2.
fn find_break_between(
    bars: &[BarFeature],
    novelty: &[f32],
    drop1_end: usize,
    drop2_start: usize,
) -> Option<usize> {
    if drop2_start <= drop1_end + 4 {
        return None;
    }
    let lo = drop1_end.saturating_sub(2);
    let hi = (drop1_end + 6).min(drop2_start.saturating_sub(4));
    if hi < lo {
        return Some(drop1_end.min(drop2_start.saturating_sub(4)));
    }
    // Look for where low energy drops off after Drop 1.
    (lo..=hi).max_by(|&a, &b| {
        let drop_a = (bars[a.saturating_sub(1)].low - bars[a].low).max(0.0) + novelty[a] * 0.5;
        let drop_b = (bars[b.saturating_sub(1)].low - bars[b].low).max(0.0) + novelty[b] * 0.5;
        drop_a.partial_cmp(&drop_b).unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Finds a melodic/vocal bridge section inside a long breakdown.
fn find_bridge(
    bars: &[BarFeature],
    novelty: &[f32],
    from_bar: usize,
    to_bar: usize,
) -> Option<usize> {
    if to_bar <= from_bar + 4 {
        return None;
    }
    (from_bar..=to_bar).max_by(|&a, &b| {
        let sa = novelty[a] + bars[a].mid * 0.4;
        let sb = novelty[b] + bars[b].mid * 0.4;
        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Finds the Outro mix-out cue point.
fn find_outro(
    bars: &[BarFeature],
    novelty: &[f32],
    after_last_drop: usize,
    last_audible: usize,
) -> Option<usize> {
    if last_audible <= 8 {
        return None;
    }
    let lo = after_last_drop.min(last_audible.saturating_sub(4));
    let hi = last_audible.saturating_sub(4).max(lo);
    if lo >= hi {
        return Some(last_audible.saturating_sub(8));
    }
    // Look for the sharpest step-down in total/mid energy near `after_last_drop`.
    let search_hi = (lo + 16).min(hi);
    (lo..=search_hi).max_by(|&a, &b| {
        let step_a = (bars[a.saturating_sub(1)].total - bars[a].total).max(0.0) + novelty[a] * 0.5;
        let step_b = (bars[b.saturating_sub(1)].total - bars[b].total).max(0.0) + novelty[b] * 0.5;
        step_a.partial_cmp(&step_b).unwrap_or(std::cmp::Ordering::Equal)
    })
}

/// Removes overlapping candidates while allowing `Fake` cues to sit 1–3 bars
/// before a Drop.
fn deduplicate_candidates(mut candidates: Vec<Candidate>) -> Vec<Candidate> {
    candidates.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.bar.cmp(&b.bar)));
    let mut kept: Vec<Candidate> = Vec::new();
    for cand in candidates {
        let clashes = kept.iter().any(|k| {
            let dist = k.bar.abs_diff(cand.bar);
            let min_gap = if cand.tight_before_drop || k.tight_before_drop {
                1
            } else {
                3
            };
            dist < min_gap || k.position_ms == cand.position_ms
        });
        if !clashes {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|c| c.bar);
    kept
}

/// Ensures every track gets 8 well-spaced, phrase-aligned cues by subdividing
/// the largest gaps with context-aware arrangement labels.
fn fill_to_eight(
    selected: &mut Vec<Candidate>,
    bars: &[BarFeature],
    novelty: &[f32],
    first_bar: usize,
    last_audible: usize,
    first_drop: Option<DropRegion>,
    second_drop: Option<DropRegion>,
) {
    let mut guard = 0;
    while selected.len() < TARGET_CUES && guard < 32 {
        guard += 1;
        selected.sort_by_key(|c| c.bar);

        // Find the largest gap between consecutive cues (or from last cue to
        // near the end of the track).
        let mut best_gap: Option<(usize, usize)> = None;
        let mut best_span = 0_usize;

        for pair in selected.windows(2) {
            let a = pair[0].bar;
            let b = pair[1].bar;
            let span = b.saturating_sub(a);
            if span >= 6 && span > best_span {
                best_span = span;
                best_gap = Some((a, b));
            }
        }
        if let Some(last) = selected.last() {
            let tail_end = last_audible.saturating_sub(2);
            let span = tail_end.saturating_sub(last.bar);
            if span >= 8 && span > best_span {
                best_gap = Some((last.bar, tail_end));
            }
        }

        let Some((a, b)) = best_gap else { break };
        let mid = a + (b - a) / 2;
        let lo = (a + 3).min(mid);
        let hi = b.saturating_sub(3).max(mid);
        if lo > hi || hi >= bars.len() {
            break;
        }

        // Prefer the highest-novelty 4-bar/8-bar boundary near the middle of the gap.
        let pick = (lo..=hi)
            .filter(|&bar| selected.iter().all(|c| c.bar.abs_diff(bar) >= 2 && c.position_ms != bars[bar].start_ms))
            .max_by(|&x, &y| {
                let dist_x = x.abs_diff(mid) as f32 / (b - a).max(1) as f32;
                let dist_y = y.abs_diff(mid) as f32 / (b - a).max(1) as f32;
                let sx = novelty[x] + if (x.saturating_sub(first_bar)) % 8 == 0 { 0.25 } else { 0.0 } - dist_x * 0.4;
                let sy = novelty[y] + if (y.saturating_sub(first_bar)) % 8 == 0 { 0.25 } else { 0.0 } - dist_y * 0.4;
                sx.partial_cmp(&sy).unwrap_or(std::cmp::Ordering::Equal)
            });

        let Some(bar) = pick else { break };
        let (label, color_index) = label_for_gap_bar(bar, bars, selected, first_drop, second_drop, last_audible);
        selected.push(Candidate {
            bar,
            position_ms: bars[bar].start_ms,
            label,
            color_index,
            priority: 50,
            tight_before_drop: false,
        });
    }
}

fn label_for_gap_bar(
    bar: usize,
    bars: &[BarFeature],
    existing: &[Candidate],
    first_drop: Option<DropRegion>,
    second_drop: Option<DropRegion>,
    last_audible: usize,
) -> (String, u8) {
    let has = |name: &str| existing.iter().any(|c| c.label.eq_ignore_ascii_case(name));

    if let Some(d1) = first_drop {
        if bar < d1.start_bar {
            if !has("Bass") && bars[bar].low >= 0.55 {
                return ("Bass".into(), COLOR_BASS);
            }
            if !has("Break") && bar > d1.start_bar / 2 {
                return ("Break".into(), COLOR_BREAK);
            }
            if !has("Build") && d1.start_bar.saturating_sub(bar) <= 12 {
                return ("Build".into(), COLOR_BUILD);
            }
            if !has("Intro B") {
                return ("Intro B".into(), COLOR_INTRO);
            }
        }
        if bar >= d1.start_bar && bar < d1.end_bar {
            if !has("Drop B") {
                return ("Drop B".into(), COLOR_DROP_B);
            }
            return ("Drop C".into(), COLOR_DROP_B);
        }
    }

    if let Some(d2) = second_drop {
        if let Some(d1) = first_drop {
            if bar >= d1.end_bar && bar < d2.start_bar {
                if !has("Break 2") {
                    return ("Break 2".into(), COLOR_BREAK);
                }
                if !has("Build 2") && d2.start_bar.saturating_sub(bar) <= 10 {
                    return ("Build 2".into(), COLOR_BUILD);
                }
                if !has("Bridge") {
                    return ("Bridge".into(), COLOR_BRIDGE);
                }
            }
        }
        if bar >= d2.start_bar && bar < d2.end_bar {
            if !has("Drop 2B") {
                return ("Drop 2B".into(), COLOR_DROP_B);
            }
            return ("Drop 2C".into(), COLOR_DROP_B);
        }
    }

    let frac = bar as f32 / last_audible.max(1) as f32;
    if frac >= 0.78 {
        if !has("Outro") {
            return ("Outro".into(), COLOR_OUTRO);
        }
        if !has("Outro B") {
            return ("Outro B".into(), COLOR_OUTRO);
        }
    }
    if !has("Bridge") && (0.45..0.85).contains(&frac) {
        return ("Bridge".into(), COLOR_BRIDGE);
    }
    if !has("Bass") && frac < 0.35 {
        return ("Bass".into(), COLOR_BASS);
    }
    if !has("Break") && frac < 0.55 {
        return ("Break".into(), COLOR_BREAK);
    }
    if !has("Drop") && (0.25..0.65).contains(&frac) {
        return ("Drop".into(), COLOR_DROP);
    }
    if !has("Drop 2") && (0.55..0.88).contains(&frac) {
        return ("Drop 2".into(), COLOR_DROP);
    }
    if !has("Build") {
        return ("Build".into(), COLOR_BUILD);
    }
    ("Section".into(), COLOR_BRIDGE)
}

fn fallback_short_track(bars: &[BarFeature]) -> Vec<ArrangementCue> {
    let labels = [
        ("Intro", COLOR_INTRO),
        ("Bass", COLOR_BASS),
        ("Break", COLOR_BREAK),
        ("Drop", COLOR_DROP),
        ("Drop B", COLOR_DROP_B),
        ("Break 2", COLOR_BREAK),
        ("Drop 2", COLOR_DROP),
        ("Outro", COLOR_OUTRO),
    ];
    bars.iter()
        .take(TARGET_CUES)
        .enumerate()
        .map(|(i, b)| {
            let (label, color_index) = labels[i.min(labels.len() - 1)];
            ArrangementCue {
                position_ms: b.start_ms,
                label: label.into(),
                color_index,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a synthetic 128-bar EDM track at 128 BPM (each bar = 1875 ms):
    /// - Bars  0..8:   Intro (percussive, low bass)
    /// - Bars  8..24:  Bass enters (groove)
    /// - Bars 24..36:  Break (low bass drops, mids rise)
    /// - Bars 36..38:  Fake (sudden 2-bar dip/fakeout)
    /// - Bars 38..62:  Drop (24 bars, Drop B switch-up at bar 54)
    /// - Bars 62..80:  Break 2 (low bass drops)
    /// - Bars 80..104: Drop 2 (24 bars, Drop 2B at bar 96)
    /// - Bars 104..128: Outro (energy steps down)
    fn synthetic_edm_track() -> (Vec<BandFrame>, Vec<ArrangementBeat>, u32) {
        let bar_ms = 1_875_u32;
        let total_bars = 128_u32;
        let duration_ms = total_bars * bar_ms;
        let mut beats = Vec::new();
        for bar in 0..total_bars {
            for b in 0..4_u32 {
                beats.push(ArrangementBeat {
                    beat_number: (b + 1) as u16,
                    time_ms: bar * bar_ms + (b * bar_ms) / 4,
                });
            }
        }
        // 4 frames per bar (512 frames total).
        let mut frames = Vec::with_capacity((total_bars * 4) as usize);
        for bar in 0..total_bars {
            let f = match bar {
                0..8 => BandFrame { low: 0.25, mid: 0.30, high: 0.45 },
                8..24 => BandFrame { low: 0.68, mid: 0.45, high: 0.55 },
                24..36 => BandFrame { low: 0.18, mid: 0.70, high: 0.65 },
                36..38 => BandFrame { low: 0.12, mid: 0.20, high: 0.15 }, // Fakeout dip
                38..54 => BandFrame { low: 0.96, mid: 0.85, high: 0.82 }, // Drop
                54..62 => BandFrame { low: 0.95, mid: 0.98, high: 0.95 }, // Drop B
                62..80 => BandFrame { low: 0.20, mid: 0.65, high: 0.50 }, // Break 2
                80..96 => BandFrame { low: 0.97, mid: 0.88, high: 0.84 }, // Drop 2
                96..104 => BandFrame { low: 0.96, mid: 0.99, high: 0.96 }, // Drop 2B
                _ => BandFrame { low: 0.35, mid: 0.25, high: 0.30 },       // Outro
            };
            for _ in 0..4 {
                frames.push(f);
            }
        }
        (frames, beats, duration_ms)
    }

    #[test]
    fn detects_eight_arrangement_cues_with_drops_breaks_fake_and_outro() {
        let (frames, beats, duration_ms) = synthetic_edm_track();
        let cues = detect_arrangement_cues(&frames, &beats, duration_ms, 12_800);

        assert_eq!(cues.len(), 8, "should always produce 8 cues for pads A–H: {cues:?}");

        // Strictly increasing and all snapped to bar downbeats (multiples of 1875 ms).
        for pair in cues.windows(2) {
            assert!(pair[0].position_ms < pair[1].position_ms, "cues must be strictly ascending: {cues:?}");
        }
        for cue in &cues {
            assert_eq!(cue.position_ms % 1_875, 0, "cue should snap to a downbeat: {cue:?}");
            assert!(cue.position_ms < duration_ms);
        }

        let labels: Vec<&str> = cues.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels[0], "Intro");
        assert!(labels.contains(&"Drop"), "expected Drop in {labels:?}");
        assert!(labels.contains(&"Break 2"), "expected Break 2 in {labels:?}");
        assert!(labels.contains(&"Drop 2"), "expected Drop 2 in {labels:?}");
        assert!(labels.contains(&"Outro"), "expected Outro in {labels:?}");
        assert!(
            labels.contains(&"Fake") || labels.contains(&"Break") || labels.contains(&"Bass"),
            "expected pre-drop arrangement landmark in {labels:?}"
        );
    }

    /// 16 bars of kick-free pad, then 16 bars with a 50 Hz bass, at 125 BPM
    /// (1,920 ms bars): the measured bass must step up on bar 16 exactly.
    #[test]
    fn audio_bands_put_a_bass_entry_on_the_exact_bar() {
        let rate = 44_100_u32;
        let bar_samples = (rate as usize * 1_920) / 1_000;
        let mut bands = AudioBands::new(rate);
        let samples: Vec<f32> = (0..bar_samples * 32)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let pad = 0.2 * (t * 2.0 * std::f32::consts::PI * 880.0).sin();
                let bass = if i >= bar_samples * 16 { 0.6 * (t * 2.0 * std::f32::consts::PI * 50.0).sin() } else { 0.0 };
                pad + bass
            })
            .collect();
        for chunk in samples.chunks(4_096) {
            bands.push(chunk);
        }
        let (frames, duration_ms) = bands.finish();
        assert_eq!(duration_ms, 32 * 1_920);
        let starts: Vec<u32> = (0..32).map(|b| b * 1_920).collect();
        let bars = extract_bar_features(&frames, &starts, duration_ms);
        let first_loud = bars.iter().position(|b| b.low > 0.5);
        assert_eq!(first_loud, Some(16), "bass enters on bar 16: {:?}", bars.iter().map(|b| b.low).collect::<Vec<_>>());
        assert!(bars[15].low < 0.1, "and the bar before it has none");
    }

    /// The low end is cut for the last 2 bars of the intro and the last
    /// bar of the first drop: the breaks still go on the phrase lines.
    #[test]
    fn breaks_land_on_the_phrase_after_a_low_end_cut() {
        let bar_ms = 1_875_u32;
        let total_bars = 144_u32;
        let beats: Vec<ArrangementBeat> = (0..total_bars * 4)
            .map(|i| ArrangementBeat { beat_number: (i % 4 + 1) as u16, time_ms: i * bar_ms / 4 })
            .collect();
        let groove = BandFrame { low: 0.70, mid: 0.45, high: 0.50 };
        let cut = BandFrame { low: 0.10, mid: 0.45, high: 0.50 };
        let breakdown = BandFrame { low: 0.15, mid: 0.70, high: 0.60 };
        let drop = BandFrame { low: 0.97, mid: 0.90, high: 0.85 };
        let frames: Vec<BandFrame> = (0..total_bars)
            .flat_map(|bar| {
                let f = match bar {
                    0..8 => BandFrame { low: 0.20, mid: 0.30, high: 0.40 },
                    8..30 => groove,
                    // A 2-bar cut at the end of the intro, a 1-bar one at the end of the drop.
                    30..32 | 79..80 => cut,
                    32..48 | 80..96 => breakdown,
                    48..79 | 96..128 => drop,
                    _ => BandFrame { low: 0.35, mid: 0.20, high: 0.25 },
                };
                [f; 4]
            })
            .collect();
        let cues = detect_arrangement_cues(&frames, &beats, total_bars * bar_ms, 12_800);
        let bar_of = |label: &str| cues.iter().find(|c| c.label == label).map(|c| c.position_ms / bar_ms);
        assert_eq!(bar_of("Break"), Some(32), "{cues:?}");
        assert_eq!(bar_of("Drop"), Some(48), "{cues:?}");
        assert_eq!(bar_of("Break 2"), Some(80), "{cues:?}");
        assert_eq!(bar_of("Drop 2"), Some(96), "{cues:?}");
    }

    /// Audio from 0 ms but rekordbox's grid starting a bar in: the Intro still
    /// goes on the first sound. A pickup on beat 4 puts it on the next downbeat.
    #[test]
    fn intro_sits_on_the_first_sound() {
        let (frames, _, duration_ms) = synthetic_edm_track();
        let bar_ms = 1_875_u32;
        let late_grid: Vec<ArrangementBeat> = (4..duration_ms / bar_ms * 4)
            .map(|i| ArrangementBeat { beat_number: (i % 4 + 1) as u16, time_ms: i * bar_ms / 4 })
            .collect();
        let cues = detect_arrangement_cues(&frames, &late_grid, duration_ms, 12_800);
        assert_eq!(cues[0].label, "Intro");
        assert_eq!(cues[0].position_ms, 0, "{cues:?}");

        let mut pickup = frames.clone();
        let per_bar = frames.len() / (duration_ms / bar_ms) as usize;
        // Silent first bar except its last beat.
        pickup[..per_bar * 3 / 4].fill(BandFrame::default());
        let full_grid: Vec<ArrangementBeat> =
            (0..duration_ms / bar_ms * 4).map(|i| ArrangementBeat { beat_number: (i % 4 + 1) as u16, time_ms: i * bar_ms / 4 }).collect();
        let cues = detect_arrangement_cues(&pickup, &full_grid, duration_ms, 12_800);
        assert_eq!(cues[0].position_ms, bar_ms, "{cues:?}");
    }

    #[test]
    fn works_without_beat_grid_or_waveform_using_bpm_fallback() {
        let cues = detect_arrangement_cues(&[], &[], 210_000, 12_400);
        assert_eq!(cues.len(), 8);
        for pair in cues.windows(2) {
            assert!(pair[0].position_ms < pair[1].position_ms);
        }
    }

    #[test]
    fn handles_flat_energy_track_and_still_returns_eight_cues() {
        let frames = vec![BandFrame { low: 0.7, mid: 0.7, high: 0.7 }; 400];
        let cues = detect_arrangement_cues(&frames, &[], 240_000, 12_800);
        assert_eq!(cues.len(), 8);
        assert_eq!(cues[0].label, "Intro");
    }
}
