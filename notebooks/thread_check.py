import threading


def count_numbers(n, delay=0.1):
    """Function to count numbers with a delay."""
    import time

    for i in range(n):
        print(f"Counting: {i}")
        if not is_running:
            break
        time.sleep(delay)
    print("Counting completed.")
    return "Done"


if __name__ == "__main__":
    is_running = True
    t = threading.Thread(target=count_numbers, args=(10,))

    t.start()
    t.join(0.5)  # Wait for 0.5 seconds
    is_running = False  # Signal the thread to stop
    t.join()  # Wait for the thread to finish
    print("Main thread finished.")
