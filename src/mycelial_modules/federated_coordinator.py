from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


class FederatedCoordinator:
    """
    Central coordinator for federated learning across sensor nodes.
    """

    def __init__(self, feature_dim: int = 10, device=None):
        self.device = device or torch.device("cpu")
        self.feature_dim = feature_dim

        # Global model w/ same architecture as sensor nodes
        self.global_model = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),
        ).to(self.device)

        self.registered_sensors = {}
        self.update_history = []
        self.threat_map = {}

    def register_sensor(self, sensor_id: str):
        """Register a new sensor node."""
        self.registered_sensors[sensor_id] = {
            "last_update": None,
            "contribution_count": 0,
        }
        print(f"Registered sensor: {sensor_id}")

    def aggregate_updates(self, sensor_updates: List[Dict]):
        """
        Federated averaging: aggregate model updates from multiple sensors.
        This is the core of federated learning!
        """
        if not sensor_updates:
            return None

        aggregated_weights = {}

        first_weights = sensor_updates[0]["weights"]

        for key in first_weights.keys():
            all_weights = []
            for update in sensor_updates:
                weight_array = np.array(update["weights"][key])
                all_weights.append(weight_array)

            aggregated_weights[key] = np.mean(
                all_weights, axis=0
            ).tolist()  # Just a simple avg

        state_dict = {}
        for k, v in aggregated_weights.items():
            state_dict[k] = torch.tensor(v, device=self.device)
        self.global_model.load_state_dict(state_dict)  # Global model update

        for update in sensor_updates:
            sensor_id = update["sensor_id"]
            self.threat_map[sensor_id] = update["alert_level"]
            if sensor_id in self.registered_sensors:
                self.registered_sensors[sensor_id]["last_update"] = update
                self.registered_sensors[sensor_id]["contribution_count"] += 1

        self.update_history.append(
            {
                "num_contributors": len(sensor_updates),
                "avg_alert_level": np.mean([u["alert_level"] for u in sensor_updates]),
            }
        )

        return aggregated_weights

    def get_global_weights(self):
        """Get current global model weights to distribute to sensors."""
        return {
            k: v.cpu().numpy().tolist()
            for k, v in self.global_model.state_dict().items()
        }

    def detect_network_threat(self, threshold: float = 0.7):
        """
        Detect if network-wide threat level exceeds threshold.
        """
        if not self.threat_map:
            return False, 0.0

        avg_threat = np.mean(list(self.threat_map.values()))
        return avg_threat > threshold, avg_threat

    def get_coordinator_status(self):
        """Get coordinator status for monitoring."""
        return {
            "num_sensors": len(self.registered_sensors),
            "total_updates": sum(
                s["contribution_count"] for s in self.registered_sensors.values()
            ),
            "current_threat_level": (
                np.mean(list(self.threat_map.values())) if self.threat_map else 0.0
            ),
            "active_sensors": len(
                [
                    s
                    for s in self.registered_sensors.values()
                    if s["last_update"] is not None
                ]
            ),
        }
