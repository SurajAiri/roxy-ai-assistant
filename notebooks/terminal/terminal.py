import os
import platform
import subprocess
import sys
import tempfile
import threading
import time

is_running = True
tmp_file_path = None  # We'll assign it later globally


def work():
    global is_running
    while is_running:
        sys.stdout.write("Working...\n")
        sys.stdout.flush()

        if tmp_file_path and os.path.exists(f"{tmp_file_path}.stop"):
            print("Stop file detected. Exiting work loop...")
            is_running = False
            os.remove(f"{tmp_file_path}.stop")
            break

        time.sleep(1)


def start_input_terminal_mac():
    global tmp_file_path

    # Step 1: create tempfile to get file path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".py") as tmp_file:
        tmp_file_path = tmp_file.name

    # Step 2: create input script content using that path
    input_script = f'''
import os
print("Input terminal started. Type exit to quit.")
while True:
    inp = input("User Input: ")
    if inp.lower() in ['exit', 'quit', 'q']:
        print("Exiting input terminal...")
        with open("{tmp_file_path}.stop", "w") as f:
            f.write("stop")
        break
    else:
        print(f"Received: {{inp}}")
'''

    # Step 3: write the script content to the tempfile
    with open(tmp_file_path, "w") as f:
        f.write(input_script)

    # Step 4: use AppleScript to open new Terminal window and run the script
    applescript = f"""
    tell application "Terminal"
        activate
        do script "python3 {tmp_file_path}"
    end tell
    """

    subprocess.Popen(["osascript", "-e", applescript])


if platform.system() == "Darwin":
    start_input_terminal_mac()
else:
    print("This example only supports macOS")

work_thread = threading.Thread(target=work)
work_thread.start()
