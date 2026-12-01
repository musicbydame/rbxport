/**
 * The Auto Cues panel against the mock backend: "Preview in Deck" opens deck A
 * in preview for that track only, and the next track loaded opens normally.
 */
import { expect, test } from "@playwright/test";

test("Preview in Deck previews that track once, not every track after it", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("browser-title")).toContainText("Tracks)");

  await page.getByTestId("topbar-auto-cues").click();
  const dialog = page.getByTestId("auto-cues-dialog");
  await expect(dialog).toBeVisible();
  await dialog.getByRole("button", { name: "Preview in Deck" }).first().click();
  await expect(dialog).toBeHidden();
  await expect(page.getByTestId("auto-cues-preview-banner")).toBeVisible();

  // A different browser track replaces it: no preview carried over.
  await page.locator('[role="gridcell"][data-col="title"]').nth(5).dblclick();
  await expect(page.getByTestId("auto-cues-preview-banner")).toBeHidden();
});
