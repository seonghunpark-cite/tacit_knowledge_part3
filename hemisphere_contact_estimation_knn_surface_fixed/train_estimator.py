from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from simulation_common import RADIUS

DATA_PATH = Path(__file__).with_name("hemisphere_surface_database.csv")
MODEL_PATH = Path(__file__).with_name("surface_knn_estimator.joblib")
DATABASE_PATH = Path(__file__).with_name("surface_signature_database.csv")
VALIDATION_PATH = Path(__file__).with_name("surface_knn_validation.csv")
ERROR_PLOT_PATH = Path(__file__).with_name("surface_knn_validation_error.png")
K_NEIGHBORS = 5
DISTANCE_EPSILON = 1e-8


def build_sample_features(data):
    forces = data[[f"delta_F{i}_N" for i in range(1, 6)]].to_numpy(dtype=float)
    total = forces.sum(axis=1, keepdims=True)
    valid = total[:, 0] > 1e-6
    ratios = np.divide(forces, total, out=np.zeros_like(forces), where=np.abs(total) > 1e-6)
    features = np.hstack([ratios, total])
    return features, valid


def aggregate_surface_database(data, features):
    feature_columns = ["ratio_F1", "ratio_F2", "ratio_F3", "ratio_F4", "ratio_F5", "total_force_N"]
    feature_frame = pd.DataFrame(features, columns=feature_columns, index=data.index)
    database = pd.concat([
        data[["point_id", "true_x_mm", "true_y_mm", "true_z_mm", "target_force_N"]].reset_index(drop=True),
        feature_frame.reset_index(drop=True)
    ], axis=1)
    return database, feature_columns


def estimate_points(query_features, neighbor_model, database_features, database_points, k):
    distances, indices = neighbor_model.kneighbors(query_features, n_neighbors=k)
    weights = 1.0 / np.maximum(distances, DISTANCE_EPSILON)
    weights /= weights.sum(axis=1, keepdims=True)
    predictions = np.sum(database_points[indices] * weights[:, :, None], axis=1)

    norms = np.linalg.norm(predictions, axis=1, keepdims=True)
    predictions = predictions * (RADIUS * 1000.0) / np.maximum(norms, DISTANCE_EPSILON)
    return predictions, distances, indices, weights


def main():
    data = pd.read_csv(DATA_PATH)
    features, valid = build_sample_features(data)
    data = data.loc[valid].reset_index(drop=True)
    features = features[valid]

    database, feature_columns = aggregate_surface_database(data, features)
    database_features = database[feature_columns].to_numpy(dtype=float)
    database_points = database[["true_x_mm", "true_y_mm", "true_z_mm"]].to_numpy(dtype=float)

    feature_mean = database_features.mean(axis=0)
    feature_std = database_features.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.0
    scaled_database_features = (database_features - feature_mean) / feature_std

    neighbor_model = NearestNeighbors(metric="euclidean")
    neighbor_model.fit(scaled_database_features)

    sample_scaled = (features - feature_mean) / feature_std
    predictions, distances, indices, weights = estimate_points(
        sample_scaled,
        neighbor_model,
        scaled_database_features,
        database_points,
        K_NEIGHBORS
    )
    actual = data[["true_x_mm", "true_y_mm", "true_z_mm"]].to_numpy(dtype=float)
    errors = np.linalg.norm(predictions - actual, axis=1)

    model_data = {
        "neighbor_model": neighbor_model,
        "database_features": scaled_database_features,
        "database_points_mm": database_points,
        "database_point_ids": database["point_id"].to_numpy(dtype=int),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "feature_order": feature_columns,
        "k_neighbors": K_NEIGHBORS,
        "radius_mm": RADIUS * 1000.0,
        "force_direction": data["force_direction"].iloc[0]
    }
    joblib.dump(model_data, MODEL_PATH)
    database.to_csv(DATABASE_PATH, index=False)

    validation = data.copy()
    validation["predicted_x_mm"] = predictions[:, 0]
    validation["predicted_y_mm"] = predictions[:, 1]
    validation["predicted_z_mm"] = predictions[:, 2]
    validation["position_error_mm"] = errors
    validation["nearest_distance"] = distances[:, 0]
    validation.to_csv(VALIDATION_PATH, index=False)

    print(f"Mean 3D error: {np.mean(errors):.3f} mm")
    print(f"Median 3D error: {np.median(errors):.3f} mm")
    print(f"95th percentile: {np.percentile(errors, 95):.3f} mm")
    print(f"Maximum error: {np.max(errors):.3f} mm")

    plt.figure(figsize=(7, 4.5))
    plt.hist(errors, bins=30)
    plt.xlabel("3D position error [mm]")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(ERROR_PLOT_PATH, dpi=200)
    plt.close()

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved database: {DATABASE_PATH}")
    print(f"Saved validation: {VALIDATION_PATH}")


if __name__ == "__main__":
    main()
