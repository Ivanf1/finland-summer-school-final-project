import config

import socket
import json
import time
import threading

_running = False
_thread = None
_lock = threading.Lock()

msg_counter = 1
_agv_stable = True
_cups = []

def background_network_loop():

    global msg_counter, _running

    while _running:
        try:
            print(f"Connecting to Server {config.UR3_SERVER_IP}:{config.UR3_SERVER_PORT}...")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client_socket:
                client_socket.settimeout(3.0)
                client_socket.connect((config.UR3_SERVER_IP, config.UR3_SERVER_PORT))
                print(f"Successful connected!")

                while _running:
                    start_time = time.time()

                    with _lock:
                        current_cups = list(_cups)
                        current_stable = _agv_stable

                    # build JSON-Payload
                    payload = {
                        "timestamp": time.time(),
                        "msg_id": msg_counter,
                        "agv_stable": current_stable,
                        "cups": current_cups
                    }

                    # transform json to ndjson
                    json_data = json.dumps(payload) + "\n"

                    # send data over socket
                    client_socket.sendall(json_data.encode('utf-8'))

                    msg_counter += 1

                    elapsed = time.time() - start_time
                    sleep_time = max(0.01, 0.333 - elapsed)
                    time.sleep(sleep_time)

        except (socket.error, socket.timeout, ConnectionResetError) as e:
            print(f"Connection error: {e}. Try again ...")
            time.sleep(2)


def start_network(ip = config.UR3_SERVER_IP, port = config.UR3_SERVER_PORT):
    """Starts the Netzwerk-Thread."""
    global SERVER_IP, SERVER_PORT, _running, _thread
    SERVER_IP = ip
    SERVER_PORT = port
    _running = True
    _thread = threading.Thread(target=background_network_loop, daemon=True)
    _thread.start()
    print("TCP Client started.")

def stop_network():
    """Stops the Netzwerk-Thread."""
    global _running
    _running = False
    print("TCP Client stopped.")

def send_cups_data(cups, agv_stable=True):
    global _cups, _agv_stable
    with _lock:
        _cups = cups
        _agv_stable = agv_stable