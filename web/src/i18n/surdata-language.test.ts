/*
Copyright (C) 2026 SurData

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
*/
import { afterEach, describe, expect, it, vi } from 'vitest'

describe('SurData interface language', () => {
  afterEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
  })

  it('defaults to English for a new visitor with a Chinese browser', async () => {
    localStorage.clear()
    vi.spyOn(navigator, 'language', 'get').mockReturnValue('zh-CN')
    const { default: i18n } = await import('./config')
    expect(i18n.resolvedLanguage).toBe('en')
  })

  it('retains a user-selected language', async () => {
    const { default: i18n } = await import('./config')
    await i18n.changeLanguage('zhCN')
    expect(localStorage.getItem('i18nextLng')).toBe('zhCN')
    await i18n.changeLanguage()
    expect(i18n.resolvedLanguage).toBe('zhCN')
    await i18n.changeLanguage('en')
    expect(localStorage.getItem('i18nextLng')).toBe('en')
  })
})
