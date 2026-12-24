import os
Import("env")

framework_dir = env.PioPlatform().get_package_dir("framework-arduinoespressif32")
if framework_dir:
    fs_inc = os.path.join(framework_dir, "libraries", "FS", "src")
    if os.path.isdir(fs_inc):
        env.Append(CPPPATH=[fs_inc])
