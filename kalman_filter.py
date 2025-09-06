import numpy as np

class KalmanFilter3D:
    def __init__(self, process_variance=1e-5, measurement_variance=1e-2):
        # State: [x, y, z, vx, vy, vz]
        self.x = np.zeros((6, 1))
        self.P = np.eye(6)
        self.F = np.eye(6)
        dt = 1.0  # Time step
        for i in range(3):
            self.F[i, i+3] = dt
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1
        self.H[1, 1] = 1
        self.H[2, 2] = 1
        self.Q = process_variance * np.eye(6)
        self.R = measurement_variance * np.eye(3)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:3].flatten()

    def update(self, measurement):
        z = np.array(measurement).reshape((3, 1))
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:3].flatten()

    def process(self, measurement):
        self.predict()
        return self.update(measurement) 