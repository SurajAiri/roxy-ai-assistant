# creates new terminal window on macOS for user input while main thread is working
# closes both when user types 'exit' in the new terminal

import atexit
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

    with tempfile.NamedTemporaryFile(delete=False, suffix=".py") as tmp_file:
        tmp_file_path = tmp_file.name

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

    with open(tmp_file_path, "w") as f:
        f.write(input_script)

    applescript = f"""
    tell application "Terminal"
        activate
        do script "python3 {tmp_file_path}"
        set newWindow to front window
        repeat
            delay 1
            try
                if not busy of front tab of newWindow then exit repeat
            on error
                -- ignore errors
            end try
        end repeat
        close newWindow
    end tell
    """

    subprocess.Popen(["osascript", "-e", applescript])


def cleanup():
    global tmp_file_path
    if tmp_file_path and os.path.exists(tmp_file_path):
        os.remove(tmp_file_path)
    stop_file = f"{tmp_file_path}.stop"
    if tmp_file_path and os.path.exists(stop_file):
        os.remove(stop_file)


atexit.register(cleanup)


if platform.system() == "Darwin":
    start_input_terminal_mac()
else:
    print("This example only supports macOS")

work_thread = threading.Thread(target=work)
work_thread.start()
work_thread.join()
