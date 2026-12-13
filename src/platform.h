#pragma once

/* How much brighter than SDR white the display shows right now: 1 until something on
 * screen uses HDR, then it follows the brightness setting. macOS only. */
float platform_display_headroom(void);
/* The most it could show (1 on SDR displays). */
float platform_display_potential_headroom(void);
