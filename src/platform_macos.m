#import <AppKit/AppKit.h>

#include "platform.h"

float platform_display_headroom(void)
{
    @autoreleasepool
    {
        NSScreen *screen = NSApp.keyWindow.screen ?: NSScreen.mainScreen;
        return screen ? (float)screen.maximumExtendedDynamicRangeColorComponentValue : 1.0f;
    }
}

float platform_display_potential_headroom(void)
{
    @autoreleasepool
    {
        NSScreen *screen = NSApp.keyWindow.screen ?: NSScreen.mainScreen;
        return screen ? (float)screen.maximumPotentialExtendedDynamicRangeColorComponentValue : 1.0f;
    }
}
