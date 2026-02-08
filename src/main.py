import time

import torch
import torch.optim as optim
from mycelial_modules.federated_coordinator import FederatedCoordinator
from mycelial_modules.sensor_node import SensorNode
from simulation_modules.mqtt_connection import SimulatedMQTTCommunicator
from simulation_modules.traffic_simulator import DistributedTrafficSimulator


def run_simulation(num_sensors=5, num_rounds=10, samples_per_round=100):
    """Run the federated IDS simulation."""
    print("Initializing Federated IDS Simulation\n")

    mqtt = SimulatedMQTTCommunicator()
    mqtt.connect("coordinator")

    coordinator = FederatedCoordinator(feature_dim=10)

    sensors = {}
    optimizers = {}

    for i in range(num_sensors):
        sensor_id = f"sensor_{i}"
        sensor = SensorNode(sensor_id, feature_dim=10)
        sensors[sensor_id] = sensor
        optimizers[sensor_id] = optim.Adam(sensor.local_model.parameters(), lr=0.0001)
        coordinator.register_sensor(sensor_id)

        def create_handler(s):
            return lambda msg: s.apply_global_update(msg["weights"])

        mqtt.subscribe(mqtt.GLOBAL_MODEL_TOPIC, create_handler(sensor))

    traffic_sim = DistributedTrafficSimulator(num_sensors=num_sensors)
    print(f"\nStarting Sim w/ {num_rounds} rounds\n")

    for round_num in range(num_rounds):
        print(f"\n--- Round {round_num + 1}/{num_rounds} ---")
        round_data = traffic_sim.generate_round(samples_per_sensor=samples_per_round)
        sensor_updates = []

        for sensor_id, sensor in sensors.items():
            features, labels = round_data[sensor_id]
            for epoch in range(5):  # Local epochs
                loss = sensor.train_local(
                    features, labels, optimizers[sensor_id]
                )  # Local training will be done
            sensor.process_traffic(features)

            update = sensor.get_model_update()  # Get general model update
            sensor_updates.append(update)

            print(f"  {sensor_id}: loss={loss:.4f}, alert={update['alert_level']:.3f}")

        global_weights = coordinator.aggregate_updates(sensor_updates)
        if global_weights:
            mqtt.publish_global_model(global_weights)  # Now broadcast to global model

        is_threat, threat_level = coordinator.detect_network_threat(
            threshold=0.7
        )  # Now check for threats
        if is_threat:
            print(f"NETWORK THREAT DETECTED! Level: {threat_level:.3f}")
            affected = [sid for sid, s in sensors.items() if s.alert_level > 0.6]
            mqtt.publish_threat_alert(threat_level, affected)

        status = coordinator.get_coordinator_status()
        print(
            f"Network: {status['active_sensors']}/{status['num_sensors']} sensors, "
            f"threat={status['current_threat_level']:.3f}"
        )

        time.sleep(0.5)

    print("\nSIMULATION COMPLETE")
    print(f"\nFinal Stats:")
    for sensor_id, sensor in sensors.items():
        status = sensor.get_status()
        print(
            f"{sensor_id}: accuracy={status['recent_accuracy']:.3f}, "
            f"alert={status['alert_level']:.3f}"
        )

    final_status = coordinator.get_coordinator_status()
    print(
        f"\nCoordinator: {final_status['total_updates']} total updates, "
        f"final threat={final_status['current_threat_level']:.3f}"
    )

    mqtt.disconnect()


if __name__ == "__main__":
    run_simulation(num_sensors=20, num_rounds=100, samples_per_round=500)
