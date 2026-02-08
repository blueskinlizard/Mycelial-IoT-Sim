import random
from typing import List, Tuple

import numpy as np
import torch


class TrafficSimulator:
    """
    Generates synthetic network traffic for testing federated IDS.
    Simulates both benign traffic and various attack patterns.
    """

    def __init__(self, feature_dim: int = 10, seed: int = 42):
        self.feature_dim = feature_dim
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)

        self.benign_mean = np.array([0.3, 0.2, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2, 0.3, 0.2])
        self.benign_std = np.array(
            [0.1, 0.08, 0.05, 0.12, 0.07, 0.09, 0.06, 0.08, 0.1, 0.07]
        )

        self.attack_patterns = {
            "dos": {
                "mean": np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.9, 0.8, 0.7, 0.6]),
                "std": np.array(
                    [0.15, 0.12, 0.1, 0.08, 0.05, 0.09, 0.13, 0.14, 0.12, 0.11]
                ),
            },
            "port_scan": {
                "mean": np.array([0.2, 0.9, 0.8, 0.1, 0.9, 0.8, 0.3, 0.2, 0.4, 0.3]),
                "std": np.array(
                    [0.08, 0.15, 0.13, 0.05, 0.14, 0.12, 0.09, 0.07, 0.1, 0.08]
                ),
            },
            "brute_force": {
                "mean": np.array([0.4, 0.3, 0.2, 0.8, 0.9, 0.7, 0.5, 0.4, 0.6, 0.5]),
                "std": np.array(
                    [0.1, 0.09, 0.07, 0.14, 0.15, 0.12, 0.11, 0.1, 0.12, 0.1]
                ),
            },
            "data_exfil": {
                "mean": np.array([0.5, 0.4, 0.9, 0.8, 0.3, 0.2, 0.4, 0.9, 0.8, 0.7]),
                "std": np.array(
                    [0.11, 0.1, 0.15, 0.14, 0.09, 0.07, 0.1, 0.15, 0.14, 0.13]
                ),
            },
        }

    def generate_batch(
        self, batch_size: int, attack_ratio: float = 0.3
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a batch of network traffic samples.
        """
        features = []
        labels = []

        num_attacks = int(batch_size * attack_ratio)
        num_benign = batch_size - num_attacks

        for _ in range(num_benign):  # benign traffic
            sample = np.random.normal(self.benign_mean, self.benign_std)
            sample = np.clip(sample, 0, 1)
            features.append(sample)
            labels.append(0)

        for _ in range(num_attacks):  # Attack traffic
            attack_type = random.choice(list(self.attack_patterns.keys()))
            pattern = self.attack_patterns[attack_type]
            sample = np.random.normal(pattern["mean"], pattern["std"])
            sample = np.clip(sample, 0, 1)
            features.append(sample)
            labels.append(1)

        combined = list(zip(features, labels))
        random.shuffle(combined)
        features, labels = zip(*combined)

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )

    def generate_attack_wave(
        self, batch_size: int, attack_type: str = "dos"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a batch of specific attack type (given cybersec attacks usually aren't independently occurring).
        """
        if attack_type not in self.attack_patterns:
            attack_type = "dos"

        pattern = self.attack_patterns[attack_type]
        features = []

        for _ in range(batch_size):
            sample = np.random.normal(pattern["mean"], pattern["std"])
            sample = np.clip(sample, 0, 1)
            features.append(sample)

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.ones(batch_size, dtype=torch.long),
        )

    def generate_sensor_stream(self, num_samples: int, attack_probability: float = 0.3):
        """
        Generate a continuous stream of traffic for a sensor.
        """
        for i in range(0, num_samples, 32):  # Batch size 32
            batch_size = min(32, num_samples - i)

            wave_factor = 1 + 0.5 * np.sin(
                i / 100
            )  #  Some sin magic to simulate "waves" of attacks
            current_attack_ratio = min(0.9, attack_probability * wave_factor)

            yield self.generate_batch(batch_size, current_attack_ratio)

    def get_feature_names(self) -> List[str]:
        """Get feature names for vis"""
        return [
            "packet_rate",
            "unique_ports",
            "payload_size",
            "connection_duration",
            "failed_connections",
            "protocol_anomaly",
            "bandwidth_usage",
            "packet_fragmentation",
            "tcp_flags_anomaly",
            "dns_query_rate",
        ]


class DistributedTrafficSimulator:
    """
    Simulates traffic across multiple sensors in different network zones.
    """

    def __init__(self, num_sensors: int = 5, feature_dim: int = 10):
        self.num_sensors = num_sensors
        self.feature_dim = feature_dim

        self.simulators = {
            f"sensor_{i}": TrafficSimulator(feature_dim, seed=42 + i)
            for i in range(num_sensors)
        }

        self.sensor_attack_rates = {
            f"sensor_{i}": 0.2 + (i * 0.1) % 0.5 for i in range(num_sensors)
        }

    def generate_round(self, samples_per_sensor: int = 100):
        """
        Generate one round of data for all sensors.
        """
        round_data = {}

        for sensor_id, simulator in self.simulators.items():
            attack_rate = self.sensor_attack_rates[sensor_id]
            features, labels = simulator.generate_batch(
                samples_per_sensor, attack_ratio=attack_rate
            )
            round_data[sensor_id] = (features, labels)

        return round_data

    def simulate_coordinated_attack(
        self, target_sensors: List[str], attack_type: str = "dos"
    ):
        """
        Simulate coordinated attack on specific sensors.
        """
        attack_data = {}

        for sensor_id in target_sensors:
            if sensor_id in self.simulators:
                simulator = self.simulators[sensor_id]
                features, labels = simulator.generate_attack_wave(100, attack_type)
                attack_data[sensor_id] = (features, labels)

        return attack_data
