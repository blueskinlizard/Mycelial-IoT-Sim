import json
import threading
import time
from typing import Callable, Dict

import paho.mqtt.client as mqtt


class MQTTCommunicator:
    """
    Handles MQTT pub/sub for federated sensor network.
    """

    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883):

        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client = None
        self.message_handlers = {}

        # MQTT topics
        self.SENSOR_UPDATE_TOPIC = "myfides/sensor/update"
        self.GLOBAL_MODEL_TOPIC = "myfides/coordinator/global_model"
        self.THREAT_ALERT_TOPIC = "myfides/coordinator/threat_alert"
        self.SENSOR_STATUS_TOPIC = "myfides/sensor/status"

    def connect(self, client_id: str):
        """Connect to MQTT broker."""
        self.client = mqtt.Client(client_id=client_id)

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

        try:
            self.client.connect(self.broker_host, self.broker_port, 60)
            self.client.loop_start()
            print(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
            return True
        except Exception as e:
            print(f"Failed to connect to MQTT broker: {e}")
            return False

    def disconnect(self):
        """Disconnect from MQTT broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()

    def _on_connect(self, client, userdata, flags, rc):
        """Callback when connected to broker."""
        if rc == 0:
            print("MQTT connection successful")
        else:
            print(f"MQTT connection failed with code {rc}")

    def _on_message(self, client, userdata, msg):
        """Callback when message received."""
        topic = msg.topic

        try:
            payload = json.loads(msg.payload.decode())

            if topic in self.message_handlers:
                self.message_handlers[topic](
                    payload
                )  # Route to our appropriate handler
        except json.JSONDecodeError:
            print(f"Failed to decode message on topic {topic}")
        except Exception as e:
            print(f"Error handling message: {e}")

    def subscribe(self, topic: str, handler: Callable):
        """Subscribe to topic with custom handler."""
        self.message_handlers[topic] = handler
        self.client.subscribe(topic)
        print(f"Subscribed to {topic}")

    def publish_sensor_update(self, sensor_update: Dict):
        """Publish sensor model update."""
        self.client.publish(self.SENSOR_UPDATE_TOPIC, json.dumps(sensor_update), qos=1)

    def publish_global_model(self, global_weights: Dict):
        """Publish global model (coordinator only)."""
        message = {"weights": global_weights, "timestamp": time.time()}
        self.client.publish(self.GLOBAL_MODEL_TOPIC, json.dumps(message), qos=1)

    def publish_threat_alert(self, threat_level: float, sensors_affected: list):
        """Publish network-wide threat alert."""
        alert = {
            "threat_level": threat_level,
            "sensors_affected": sensors_affected,
            "timestamp": time.time(),
        }
        self.client.publish(
            self.THREAT_ALERT_TOPIC, json.dumps(alert), qos=2  # Highest QoS for alerts
        )

    def publish_sensor_status(self, status: Dict):
        """Publish sensor status heartbeat."""
        self.client.publish(
            self.SENSOR_STATUS_TOPIC,
            json.dumps(status),
            qos=0,
        )


class SimulatedMQTTCommunicator:
    """
    Simulated MQTT for testing without actual broker (as actual broker has genuine latency that makes it inefficient to mass-test).
    """

    def __init__(self):
        self.subscribers = {}
        self.message_queue = []

        # Same topic names
        self.SENSOR_UPDATE_TOPIC = "myfides/sensor/update"
        self.GLOBAL_MODEL_TOPIC = "myfides/coordinator/global_model"
        self.THREAT_ALERT_TOPIC = "myfides/coordinator/threat_alert"
        self.SENSOR_STATUS_TOPIC = "myfides/sensor/status"

        print("Using simulated MQTT (no broker required)")

    def connect(self, client_id: str):
        """Simulate connection."""
        print(f"Simulated MQTT client {client_id} connected")
        return True

    def disconnect(self):
        """Simulate disconnection."""
        print("Simulated MQTT client disconnected")

    def subscribe(self, topic: str, handler: Callable):
        """Subscribe to topic."""
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append(handler)
        print(f"Subscribed to {topic} (simulated)")

    def publish(self, topic: str, message: Dict):
        """Publish message to subscribers."""
        if topic in self.subscribers:
            for handler in self.subscribers[topic]:
                threading.Timer(0.1, handler, args=[message]).start()

    def publish_sensor_update(self, sensor_update: Dict):
        """Publish sensor update."""
        self.publish(self.SENSOR_UPDATE_TOPIC, sensor_update)

    def publish_global_model(self, global_weights: Dict):
        """Publish global model."""
        message = {"weights": global_weights, "timestamp": time.time()}
        self.publish(self.GLOBAL_MODEL_TOPIC, message)

    def publish_threat_alert(self, threat_level: float, sensors_affected: list):
        """Publish threat alert."""
        alert = {
            "threat_level": threat_level,
            "sensors_affected": sensors_affected,
            "timestamp": time.time(),
        }
        self.publish(self.THREAT_ALERT_TOPIC, alert)

    def publish_sensor_status(self, status: Dict):
        """Publish status."""
        self.publish(self.SENSOR_STATUS_TOPIC, status)
