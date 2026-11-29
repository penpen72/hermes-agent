import bpy, sys
bpy.ops.preferences.addon_install(filepath=sys.argv[-1], overwrite=True)
bpy.ops.preferences.addon_enable(module="addon")
bpy.ops.wm.save_userpref()
print("ENABLED", "addon" in bpy.context.preferences.addons)
