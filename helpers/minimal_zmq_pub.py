import zmq
import time
import logging

print("Minimal ZMQ Publisher script starting...")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_minimal_publisher(zmq_pub_url="tcp://127.0.0.1:15556"):
    print(f"run_minimal_publisher function called with URL: {zmq_pub_url}")
    context = zmq.Context()
    print("ZMQ context created.")
    publisher = context.socket(zmq.PUB)
    print("ZMQ PUB socket created.")
    try:
        publisher.bind(zmq_pub_url)
        logging.info(f"Minimal ZMQ PUB socket bound to {zmq_pub_url}")
        print(f"Minimal publisher bound to {zmq_pub_url}. Allowing subscriber to connect...")
        time.sleep(1) # Allow 1 second for subscriber to connect before sending
        print("Starting to send messages...")
        message_count = 0
        while True:
            message = f"Minimal Test Message: {message_count}"
            publisher.send_string(message)
            logging.info(f"Sent: {message}")
            message_count += 1
            time.sleep(1) # Send one message per second
    except zmq.error.ZMQError as e:
        logging.error(f"ZMQ Error: {e}")
    except KeyboardInterrupt:
        logging.info("Minimal publisher stopped by user.")
    finally:
        publisher.close(linger=0)
        context.term()
        logging.info("Minimal ZMQ publisher resources closed.")

if __name__ == "__main__":
    run_minimal_publisher()
