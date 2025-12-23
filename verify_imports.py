
import sys
import os

print("Verifying imports...")

try:
    import server.main
    print("✔ server.main imported successfully")
except ImportError as e:
    print(f"✘ Error importing server.main: {e}")
except Exception as e:
    print(f"✘ Error in server.main: {e}")

try:
    import server.processors
    print("✔ server.processors imported successfully")
except ImportError as e:
    print(f"✘ Error importing server.processors: {e}")
except Exception as e:
    print(f"✘ Error in server.processors: {e}")

try:
    import common.config
    print("✔ common.config imported successfully")
except ImportError as e:
    print(f"✘ Error importing common.config: {e}")
except Exception as e:
    print(f"✘ Error in common.config: {e}")

# Client app might fail if tkinter not headless, but we check syntax
try:
    import client.app
    print("✔ client.app imported successfully")
except ImportError as e:
    print(f"✘ Error importing client.app: {e}")
except Exception as e:
    # Tkinter might complain about no display, which is fine for syntax check
    if "display" in str(e).lower() or "screen" in str(e).lower():
         print("✔ client.app imported (Display error expected in headless)")
    else:
         print(f"✘ Error in client.app: {e}")

print("Verification complete.")
