import sys
import threading
import time

from ptyprocess import PtyProcessUnicode

is_running = True

input_script = """
print("Input terminal started. Type exit to quit.")
while True:
    inp = input("User Input: ")
    if inp.lower() in ['exit', 'quit', 'q']:
        print("Exiting input terminal...")
        break
    else:
        print(f"Received: {inp}")
"""


def run_input_loop():
    # Run the input loop as a subprocess in a pty
    # We'll launch python with -c and the input_script inline
    global is_running

    # Start the child process
    p = PtyProcessUnicode.spawn(["python3", "-c", input_script])

    try:
        while is_running:
            # Read output line (non-blocking with timeout)
            try:
                line = p.readline(timeout=0.1)
            except EOFError:
                print("Input subprocess closed")
                break

            if line:
                print(f"[Input subprocess]: {line.strip()}")

            # Check if subprocess exited
            if not p.isalive():
                print("Input subprocess ended")
                break

    finally:
        p.close()
        is_running = False


def work():
    global is_running
    while is_running:
        sys.stdout.write("Working...\n")
        sys.stdout.flush()
        time.sleep(1)


# Start input loop thread
input_thread = threading.Thread(target=run_input_loop)
input_thread.start()

# Start work loop
work_thread = threading.Thread(target=work)
work_thread.start()

# Wait for input thread to finish
input_thread.join()

# Stop working thread too
is_running = False
work_thread.join()

print("Main program exiting.")
