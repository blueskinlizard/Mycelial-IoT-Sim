from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SensorNode(nn.Module):
    """
    Sensor node for federated intrusion detection.
    """

    def __init__(self, sensor_id: str, feature_dim: int = 10, device=None):
        super().__init__()
        self.device = device or torch.device("cpu")
        self.sensor_id = sensor_id
        self.feature_dim = feature_dim

        self.local_model = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2),  # We'll do binary classification
        ).to(self.device)

        self.alert_level = torch.tensor(0.0, device=self.device)  # 0-1 threat level
        self.connections = {}
        self.traffic_buffer = []

        self.local_loss_history = []
        self.detection_accuracy = []

    def process_traffic(self, traffic_features: torch.Tensor):
        """
        Process incoming network traffic and detect anomalies.
        """
        with torch.no_grad():
            logits = self.local_model(traffic_features)
            predictions = F.softmax(logits, dim=1)
            attack_prob = predictions[:, 1].mean()
            self.alert_level = (
                0.7 * self.alert_level + 0.3 * attack_prob
            )  # 70/30 split based on alert level and attack probability
        return predictions

    def train_local(
        self,
        traffic_batch: torch.Tensor,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ):
        """
        Local training on sensor's own data.
        """
        self.local_model.train()
        optimizer.zero_grad()

        logits = self.local_model(traffic_batch)
        loss = F.cross_entropy(logits, labels)

        loss.backward()
        optimizer.step()

        self.local_loss_history.append(loss.item())

        with torch.no_grad():
            predictions = torch.argmax(logits, dim=1)
            accuracy = (predictions == labels).float().mean()
            self.detection_accuracy.append(accuracy.item())

        return loss.item()

    def get_model_update(self):
        """
        Get model weights to share with coordinator.
        Returns state dict that can be serialized for MQTT.
        """
        return {
            "sensor_id": self.sensor_id,
            "weights": {
                k: v.cpu().numpy().tolist()
                for k, v in self.local_model.state_dict().items()
            },
            "alert_level": float(self.alert_level.cpu()),
            "samples_processed": len(self.traffic_buffer),
        }

    def apply_global_update(self, global_weights: Dict):
        """
        Apply aggregated weights from federated coordinator.
        """
        state_dict = {}
        for k, v in global_weights.items():
            if isinstance(v, list):
                state_dict[k] = torch.tensor(v, device=self.device)
            else:
                state_dict[k] = v

        self.local_model.load_state_dict(state_dict)

    def compute_threat_score(self, neighbor_alerts: Dict[str, float]):
        """
        Aggregate threat intelligence from connected sensors.
        """
        if not neighbor_alerts:
            return float(self.alert_level)

        neighbor_avg = np.mean(list(neighbor_alerts.values()))
        combined_threat = (
            0.6 * float(self.alert_level) + 0.4 * neighbor_avg
        )  # 60/40 split for neighbor average and current alert level
        return combined_threat

    def get_status(self):
        """Get sensor status for monitoring."""
        return {
            "sensor_id": self.sensor_id,
            "alert_level": float(self.alert_level),
            "recent_accuracy": (
                np.mean(self.detection_accuracy[-10:])
                if self.detection_accuracy
                else 0.0
            ),
            "samples_seen": len(self.traffic_buffer),
            "num_connections": len(self.connections),
        }
