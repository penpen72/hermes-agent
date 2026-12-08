# Rebuild the complete model on the rig (full_model.build, ~2 min): python3 send.py cmd_fullmodel.py
import importlib, time, mhpose, full_model
importlib.reload(full_model); importlib.reload(mhpose)
t0 = time.time()
print(full_model.build(), "%.0f s" % (time.time() - t0))
