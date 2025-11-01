# import threading
# import time

# is_running = True


# def work():
#     global is_running
#     while is_running:
#         print("Working...")
#         time.sleep(1)


# def input_thread():
#     global is_running
#     inp = input("User Input: ")
#     if inp.lower() in ["exit", "quit", "q"]:
#         is_running = False
#         print("Exiting...")


# threading.Thread(target=input_thread, daemon=True).start()

# threading.Thread(target=work).start()

import platform
import subprocess
import sys
import threading
import time

is_running = True


def work():
    global is_running
    while is_running:
        sys.stdout.write("Working...\n")  # Print output to main terminal
        sys.stdout.flush()  # Flush the output
        time.sleep(1)


def input_thread():
    global is_running
    inp = input("User Input (type 'exit' to quit): ")
    if inp.lower() in ["exit", "quit", "q"]:
        is_running = False
        sys.stdout.write("Exiting...\n")  # Exiting message in main terminal
        sys.stdout.flush()


def start_input_terminal():
    if platform.system() == "Windows":
        # For Windows (Command Prompt or PowerShell)
        subprocess.run(
            [
                "start",
                "cmd",
                "/K",
                "python",
                "-c",
                "from __main__ import input_thread; input_thread()",
            ],
            shell=True,
        )
    else:
        # For Linux/Mac (gnome-terminal, xterm, etc.)
        subprocess.run(
            [
                "gnome-terminal",
                "--",
                "python3",
                "-c",
                "from __main__ import input_thread; input_thread()",
            ]
        )


# Start the input terminal in a separate window
start_input_terminal()

# Start the work thread in the main terminal
work_thread = threading.Thread(target=work)
work_thread.start()
