# ml_project_intro_to_5g
# Channel State Information (CSI) Prediction in 5G Wireless Systems using Machine Learning

##  Abstract
In 5G and beyond wireless networks, **Channel State Information (CSI)** plays a vital role in ensuring optimal communication performance. It characterizes how signals propagate from the transmitter to the receiver, influenced by multipath fading, mobility, and environmental noise.  
Accurate CSI prediction allows for **adaptive modulation**, **beamforming**, and **resource allocation**, directly improving throughput and energy efficiency.

This project explores the potential of **Machine Learning (ML)** techniques—specifically **Support Vector Machines (SVM)** and **Convolutional Neural Networks (CNN)**—to predict CSI under **realistic noise and channel variation conditions**. Both models are trained and evaluated on synthetic CSI datasets designed to mimic real-world wireless channel behaviors.

---

## Objective
To **evaluate and improve the robustness of Channel State Information (CSI) prediction** in **5G wireless communication systems** by applying **Machine Learning techniques**, namely **Support Vector Machines (SVM)** and **Convolutional Neural Networks (CNN)**, and comparing their performance under **realistic channel variations and noise conditions**.

---

## Background and Motivation
In 5G networks, communication channels are highly dynamic due to user mobility, multipath propagation, and Doppler effects.  
Traditional analytical methods (e.g., Kalman filtering or autoregressive models) have limitations in adapting to complex, nonlinear, and time-varying environments.

Machine Learning, with its data-driven capability, provides a robust alternative for CSI estimation and prediction.  
- **SVM** is effective for regression problems in small to medium datasets and can model nonlinear dependencies using kernel functions.  
- **CNNs**, on the other hand, excel at extracting hierarchical spatial and spectral features, making them well-suited for analyzing CSI subcarrier structures.

This project bridges these two paradigms, comparing the classical SVM and modern CNN to understand their trade-offs in CSI prediction accuracy, generalization, and robustness.

---

## Methodology

### 1. **Dataset Creation**
To simulate CSI values for multiple subcarriers in an OFDM-based system:
- Complex-valued CSI samples are generated using Gaussian random variables.
- Both real and imaginary components are modeled separately.
- A small amount of temporal noise is added to represent fast-fading effects.

```python
def generate_csi_samples(num_samples=3000, num_subcarriers=64):
    real = np.random.normal(0, 1, (num_samples, num_subcarriers))
    imag = np.random.normal(0, 1, (num_samples, num_subcarriers))
    csi = real + 1j * imag
    next_csi = csi + 0.05 * np.random.randn(num_samples, num_subcarriers)
    X = np.stack([csi.real, csi.imag], axis=1)
    y = np.stack([next_csi.real, next_csi.imag], axis=1)
    return X, y

---


1. Create an `images/` folder in your GitHub repo.  
2. Upload both:
   - `Output 1.png`
   - `Output 2.png`  
3. Copy-paste the entire Markdown above into your **README.md** file on GitHub.  


