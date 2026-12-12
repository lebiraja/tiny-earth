import { expect, test, type Page } from '@playwright/test'

/** Chooses someone through the event list, which names creatures that are alive on the map. */
async function pickCreature(page: Page) {
  const events = page.locator('button.feed-event')
  await expect(events.first()).toBeVisible()
  const count = await events.count()
  for (let i = 0; i < count; i++) {
    await events.nth(i).click()
    if (await page.locator('.creature-who h2').isVisible()) return
  }
  throw new Error('No event named a living creature')
}

test('watch the demo world: map, a creature, its brain, speed and every page', async ({ page }) => {
  await page.goto('/?demo=1')
  await expect(page.getByText('Made-up data, not a real world')).toBeVisible()
  await expect(page.getByRole('heading', { level: 1 })).toContainText('World 1')
  await expect(page.locator('.map-area canvas').first()).toBeVisible()

  await pickCreature(page)
  await expect(page.locator('.creature-who h2')).not.toBeEmpty()
  await page.getByRole('tab', { name: 'Brain' }).click()
  const live = page.locator('.figure canvas').nth(1)
  await expect(live).toBeVisible()
  const before = await live.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL())
  await expect.poll(() => live.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL()), { timeout: 10_000 })
    .not.toBe(before)

  await page.getByRole('radio', { name: 'Learned in life' }).check()
  await page.getByRole('button', { name: 'Large view' }).click()
  await expect(page.getByRole('dialog')).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toBeHidden()

  const speed = page.getByRole('radio', { name: '5 days a minute' })
  if (await speed.isVisible()) {
    await speed.check()
    await expect(speed).toBeChecked()
  } else {
    await page.getByLabel('Speed').selectOption({ label: '5 days a minute' })
    await expect(page.getByLabel('Speed')).toHaveValue('20')
  }
  await page.getByRole('button', { name: 'Pause' }).click()
  await expect(page.getByRole('button', { name: 'Continue' })).toBeVisible()

  for (const [link, title] of [['Family', 'Family'], ['Discoveries', 'Discoveries'], ['Worlds', 'Worlds'], ['Lab', 'Lab']]) {
    await page.getByRole('navigation', { name: 'Pages' }).getByRole('link', { name: link }).click()
    await expect(page).toHaveURL(new RegExp(`#${link.toLowerCase()}$`))
    await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
  }
  await page.goBack()
  await expect(page).toHaveURL(/#worlds$/)
  await page.getByRole('link', { name: 'Map' }).click()
  await expect(page.locator('.map-area')).toBeVisible()
})
