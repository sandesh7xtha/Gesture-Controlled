# Advanced Gesture Control System

A comprehensive gesture control system with CNN-based gesture recognition, Kalman filtering, and real-time training capabilities.

## Features

### Core Gesture Controls
- **Mouse Movement**: Point with index finger to control cursor
- **Left Click**: Bring thumb and index finger close together
- **Right Click**: Open palm gesture
- **Scroll Mode**: Toggle with peace sign (index + middle finger)
- **Scroll Up**: Thumbs up gesture
- **Scroll Down**: Fist gesture
- **Activation Toggle**: Palm open to start/stop control

### Advanced Features
- **Kalman Filter**: Smooth cursor tracking with noise reduction
- **CNN Gesture Classification**: Deep learning-based gesture recognition
- **Real-time Training**: Collect and train custom gestures
- **GUI Interface**: User-friendly training and control interface
- **Settings Management**: Adjustable sensitivity and smoothing

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Run the GUI application:
```bash
python launch_gui.py
```

Or use the provided scripts:
- Windows: Double-click `start_gui.bat`
- Linux/Mac: Run `./start_gui.sh`

## Usage

### GUI Interface (Recommended)

The application now includes a modern GUI interface with three main tabs:

#### Control Tab
- **Start/Stop Button**: Launch or stop the gesture control system
- **Real-time Status**: Shows if the system is running
- **Quick Sensitivity Control**: Adjust sensitivity with a slider
- **Gesture Mappings**: Display of all available gestures

#### Settings Tab
- **Camera Settings**: Select camera index
- **Threshold Settings**: Adjust click and scroll thresholds
- **Smoothing Settings**: Configure cursor smoothing
- **Save Settings**: Persist your configuration

#### Help Tab
- **Getting Started Guide**: Step-by-step instructions
- **Gesture Controls**: Complete list of gestures
- **Keyboard Shortcuts**: Available shortcuts when running
- **Troubleshooting**: Common issues and solutions

### Command Line Interface

For advanced users, you can still run the original command-line version:

```bash
python gesture_control_simple.py
```

### Main Interface
The application opens with a main GUI window with three options:

1. **Start Gesture Control**: Launch the gesture control system
2. **Open Training Interface**: Access the gesture training system
3. **Settings**: Configure sensitivity and smoothing parameters

### Gesture Training

1. Open the Training Interface
2. Select a gesture class from the dropdown
3. Click "Start Collection" to begin collecting images
4. Perform the gesture in front of the camera
5. The system will automatically collect 100 images
6. Repeat for all gesture classes
7. Click "Train Model" to train the CNN classifier

### Gesture Classes
- `palm_open`: Right click
- `fist`: Scroll down
- `point`: Mouse movement
- `peace`: Toggle scroll mode
- `thumbs_up`: Scroll up
- `scroll_up`: Alternative scroll up
- `scroll_down`: Alternative scroll down

### Keyboard Shortcuts
- `a`: Toggle gesture control activation
- `s`: Toggle scroll mode
- `q`: Quit the application

## Technical Details

### Kalman Filter Implementation
The system uses Kalman filters for both X and Y coordinates to reduce noise and provide smooth cursor movement:

```python
class KalmanFilter:
    def __init__(self, dim=2):
        # State transition matrix
        self.A = np.eye(dim)
        # Measurement matrix
        self.H = np.eye(dim)
        # Process noise covariance
        self.Q = np.eye(dim) * 0.01
        # Measurement noise covariance
        self.R = np.eye(dim) * 0.1
```

### CNN Architecture
The gesture classifier uses a CNN with the following architecture:
- 3 Convolutional layers with ReLU activation
- MaxPooling layers for dimensionality reduction
- Dense layers with dropout for classification
- Softmax output for multi-class classification

### Gesture Feature Extraction
The system extracts hand landmarks using MediaPipe and calculates:
- Distances between key points
- Finger angles
- Palm openness metrics
- Relative positions of fingertips

## File Structure

```
gesture_control_advanced.py  # Main application
requirements.txt             # Python dependencies
README.md                    # This file
gesture_data/                # Training data directory
├── palm_open/              # Palm open gesture images
├── fist/                   # Fist gesture images
├── point/                  # Point gesture images
└── ...                     # Other gesture classes
gesture_model.h5            # Trained CNN model
gesture_settings.json       # User settings
```

## Customization

### Adding New Gestures
1. Add the gesture name to `class_names` in `GestureClassifier`
2. Collect training data using the training interface
3. Retrain the model

### Adjusting Parameters
Modify the settings in the GUI or edit `gesture_settings.json`:
- `sensitivity`: Mouse movement sensitivity
- `smoothing`: Cursor smoothing factor
- `click_threshold`: Distance threshold for click detection
- `scroll_threshold`: Distance threshold for scroll detection

## Troubleshooting

### Camera Issues
- Ensure your webcam is properly connected
- Check camera permissions
- Try different camera indices (0, 1, 2)

### Performance Issues
- Reduce image resolution in the camera setup
- Lower the smoothing factor
- Close other applications using the camera

### Training Issues
- Ensure good lighting during data collection
- Collect diverse angles and positions
- Use consistent gesture performance

## Future Enhancements

- Multi-hand support
- 3D gesture recognition
- Voice command integration
- Custom gesture mapping
- Machine learning model optimization
- Cross-platform compatibility improvements

## License

This project is open source and available under the MIT License. 