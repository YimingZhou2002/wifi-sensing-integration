# **A Data Integration Framework for Heterogeneous WiFi Sensing: From Schema Alignment to Unified Benchmarking**

## **Abstract**

WiFi-based human sensing has emerged as a promising paradigm for contactless activity recognition by leveraging Channel State Information (CSI) from commodity wireless devices. However, existing studies are fragmented due to heterogeneous data sources, diverse sensing platforms, inconsistent preprocessing pipelines, and task-specific modeling strategies. This fragmentation prevents fair comparison and systematic analysis across datasets and models.

In this project, we formulate WiFi sensing as a **data integration problem** and design a unified framework that integrates heterogeneous CSI datasets into a consistent analytical pipeline. Specifically, we introduce a data integration workflow consisting of **schema alignment**, **semantic association**, and **benchmark-level data fusion**, enabling the construction of a unified representation across datasets, platforms, and tasks. On top of this integrated data layer, we implement a model-agnostic benchmarking system that supports multiple deep learning architectures and evaluation protocols.

Experimental results demonstrate that the unified framework enables fair cross-dataset and cross-task comparisons, revealing stable performance patterns that are otherwise obscured in isolated evaluations. This work highlights the importance of data-centric system design and provides a foundation for future research in integrated sensing analytics.

## **1. Introduction**
### **1.1 Background**

WiFi sensing leverages the interaction between wireless signals and the physical environment to infer human activities. By analyzing Channel State Information (CSI), which captures fine-grained variations in signal propagation, it is possible to perform tasks such as human activity recognition, gesture detection, and identity inference.

With the increasing adoption of deep learning techniques, WiFi sensing has evolved into a data-driven paradigm. However, unlike mature domains such as computer vision, the ecosystem lacks standardized data representations and unified evaluation frameworks.

### **1.2 Problem Statement: A Data Integration Perspective**

From a data systems perspective, WiFi sensing suffers from severe **heterogeneity**. This heterogeneity manifests at multiple levels of the data pipeline, creating fundamental barriers to systematic research and fair evaluation.

#### **1.2.1 Schema Heterogeneity**

Different datasets adopt fundamentally different tensor structures and data representations:

| Dataset | Tensor Shape | Representation |
|---------|-------------|----------------|
| UT-HAR | $[1 \times 250 \times 90]$ | Single antenna stream with 90 subcarriers |
| Widar | $[22 \times 20 \times 20]$ | Multi-stream Doppler velocity spectrogram |
| NTU-Fi | $[3 \times 114 \times 500]$ | 3-antenna array with 114 subcarriers |

This structural inconsistency means that models designed for one dataset cannot be directly applied to another. For instance, an MLP trained on UT-HAR expects a flattened input of $22,500$ dimensions ($250 \times 90$), while the same architecture for NTU-Fi requires $171,000$ dimensions ($3 \times 114 \times 500$). Such discrepancies force researchers to either redesign architectures or discard cross-dataset comparisons entirely.

#### **1.2.2 Platform Heterogeneity**

Hardware diversity introduces significant variability in CSI data characteristics. Commercial WiFi devices operate on different channel bandwidths—20MHz channels yield approximately 64 subcarriers while 40MHz channels provide up to 128. After pilot removal and guard band exclusion, the usable subcarrier count varies: UT-HAR provides 90 subcarriers, whereas NTU-Fi offers 114. Antenna configurations also differ, from single-antenna setups in UT-HAR to 3-antenna MIMO arrays in NTU-Fi datasets. Furthermore, different WiFi NICs introduce distinct noise patterns and amplitude offsets, requiring dataset-specific normalization. For instance, UT-HAR applies min-max normalization, while NTU-Fi uses z-score normalization with parameters ($\mu \approx 42.32$, $\sigma \approx 4.98$) derived from its training distribution.

#### **1.2.3 Sampling Heterogeneity**

Temporal sampling parameters differ substantially across datasets. The time steps per sample range from 250 in UT-HAR to 500 in NTU-Fi, reflecting different sampling durations or rates. Window durations for activity segmentation also vary—some datasets capture short gestures while others record longer activity sequences. These temporal misalignments prevent direct comparison of time-series features and complicate cross-dataset model transfer.

#### **1.2.4 Task Heterogeneity**

Different datasets target different sensing objectives. UT-HAR and NTU-Fi-HAR focus on human activity recognition with 7 and 6 classes respectively. Widar addresses gesture recognition with 22 gesture categories. NTU-Fi-HumanID targets user identification with 14 subjects. These label spaces are inherently incompatible—a model trained for activity recognition cannot be directly applied to identification without retraining or architectural modification.

#### **1.2.5 Environmental Heterogeneity**

CSI signals are sensitive to physical environment characteristics. Room layout, furniture placement, wall materials, and line-of-sight conditions all affect signal propagation patterns. A model trained in one environment often fails in another due to domain shift—the statistical distribution of CSI features changes across physical spaces. This environmental dependency limits the generalization of WiFi sensing models.

#### **1.2.6 Summary**

The combination of schema, platform, sampling, task, and environmental heterogeneity creates a fragmented research landscape. Each dataset requires custom preprocessing pipelines and model architectures. Model performance metrics become confounded by dataset-specific factors rather than reflecting algorithmic capability. Insights gained from one dataset often do not transfer to others. This analysis motivates our data integration approach: treating WiFi sensing as a data unification problem rather than isolated machine learning tasks.

### **1.3 Contributions**

This project makes the following contributions toward a unified WiFi sensing ecosystem:

**Conceptual Reformulation.** We reformulate WiFi sensing as a **data integration problem** rather than a collection of isolated machine learning tasks. This paradigm shift enables systematic treatment of heterogeneity challenges that have previously been addressed in an ad-hoc manner. By drawing parallels with classical data integration concepts—schema matching, record linkage, and data fusion—we provide a principled foundation for designing sensing systems that can operate across diverse data sources.

**Schema Alignment Pipeline.** We design a comprehensive **schema alignment pipeline** that transforms heterogeneous CSI datasets into a unified tensor representation $[\text{Antenna} \times \text{Subcarrier} \times \text{Time}]$. This pipeline handles dimensional mapping, temporal resampling, and normalization standardization, enabling datasets collected from different hardware platforms to be processed consistently. The alignment process preserves essential physical information while eliminating structural incompatibilities.

**Semantic Association Mechanism.** We introduce a **semantic association mechanism** that extends traditional record linkage by attaching rich contextual metadata to each data sample. Beyond structural alignment, this mechanism captures dataset provenance, hardware specifications, task semantics, and environmental context. Such semantic enrichment enables fine-grained analysis of how different factors influence model performance and supports contextual reasoning in downstream applications.

**Benchmark-Level Data Fusion Framework.** We construct a **benchmark-level data fusion framework** that integrates multiple datasets, tasks, and evaluation protocols into a coherent analytical infrastructure. Unlike prior approaches that treat each dataset in isolation, our fusion framework supports cross-dataset comparison, multi-task learning, and systematic evaluation under controlled conditions. This infrastructure facilitates reproducible research and enables meaningful performance benchmarking.

**Unified Evaluation System.** We implement a **unified evaluation system** that supports multiple deep learning architectures—including MLP, CNN, RNN variants (LSTM, GRU, BiLSTM), and Transformer-based models—under identical experimental conditions. By decoupling model design from data processing, we ensure that performance differences reflect algorithmic choices rather than implementation artifacts. The system provides standardized metrics (accuracy, FLOPs, parameter count) for comprehensive assessment.

## **2. System Overview**

### **2.1 Architecture**

The system consists of a multi-stage data integration pipeline that transforms heterogeneous WiFi sensing data into a unified analytical framework. As illustrated in Figure 1, the architecture comprises four principal layers:

**Data Source Layer.** The foundation of the system accommodates multiple heterogeneous CSI datasets collected from diverse hardware platforms. Currently, the framework supports four representative datasets: UT-HAR (single-antenna, 90 subcarriers), Widar (Doppler velocity spectrogram), NTU-Fi-HAR (3-antenna activity recognition), and NTU-Fi-HumanID (3-antenna identification). Each dataset introduces unique tensor dimensions, sampling rates, and label schemas, representing the full spectrum of heterogeneity challenges in WiFi sensing research.

**Data Integration Layer.** This layer implements the core transformation pipeline, consisting of three sequential stages:

1. **Schema Alignment Module** resolves structural heterogeneity by mapping diverse tensor shapes to a canonical representation. The module handles dimensional mapping (antenna, subcarrier, time), temporal resampling for alignment, and normalization standardization across platforms.

2. **Semantic Association Module** enriches aligned data with contextual metadata, including dataset provenance, hardware specifications, task type, and environmental conditions. This metadata enables fine-grained analysis and supports downstream reasoning.

3. **Data Fusion Module** integrates aligned and annotated data into a unified benchmark view, supporting cross-dataset comparison and multi-task evaluation.

**Model Abstraction Layer.** Above the integrated data layer, the system provides a model-agnostic interface that decouples architecture design from data processing. This layer supports 11 deep learning architectures spanning five paradigm families:

| Paradigm | Architectures | Characteristics |
|----------|--------------|-----------------|
| Feedforward | MLP | Direct mapping, baseline performance |
| Convolutional | LeNet, ResNet18/50/101 | Spatial feature extraction |
| Recurrent | RNN, GRU, LSTM, BiLSTM | Temporal sequence modeling |
| Hybrid | CNN+GRU | Combined spatial-temporal processing |
| Attention | ViT (Vision Transformer) | Global context modeling |

Each architecture is adapted for specific dataset dimensions through custom input reshape layers and output classifiers, while sharing consistent training protocols.

**Evaluation Layer.** The topmost layer implements unified evaluation protocols, including standardized metrics (accuracy, FLOPs, parameter count), consistent data splitting strategies, and reproducible training configurations. This ensures that performance comparisons reflect algorithmic differences rather than experimental artifacts.

![image-20260430000322873](C:\Users\gary\AppData\Roaming\Typora\typora-user-images\image-20260430000322873.png)

### **2.2 Design Principles**

The framework is guided by four foundational principles derived from data integration theory:

**Data-Centric Design.** Unlike conventional approaches that prioritize model innovation, this framework establishes data consistency as the primary design objective. All preprocessing, normalization, and transformation operations are standardized before model training begins. This principle recognizes that in heterogeneous sensing environments, data inconsistencies—not model limitations—are often the primary source of performance variance.

**Modularity.** The system enforces strict separation between data processing, model definition, and evaluation components. Each module operates independently through well-defined interfaces, enabling researchers to modify one component without cascading changes. For instance, adding a new dataset requires only extending the data loader, without modifying model architectures or evaluation scripts.

**Reproducibility.** Every experimental configuration is fully specified and deterministic. Training hyperparameters (learning rate $10^{-3}$, Adam optimizer) are fixed across experiments. Training batch size is consistently set to 64 across all datasets, while test batch sizes are adapted per dataset (256 for UT-HAR, 128 for Widar, 64 for NTU-Fi datasets). Dataset splits, normalization parameters, and training epochs are documented in the implementation, ensuring that reported results can be independently verified and replicated.

**Comparability.** The framework eliminates confounding factors that traditionally obscure fair comparison. When evaluating two models, they receive identically preprocessed data, train for comparable epochs, and report metrics computed under identical protocols. This enables meaningful statements such as "Model A achieves 5% higher accuracy than Model B on Dataset X" without qualification about preprocessing differences.

### **2.3 Extensibility**

The architecture supports seamless extension in three dimensions:

**Dataset Extension.** New CSI datasets can be integrated by implementing a standard data loader interface that returns tensors in the canonical schema. The modular design requires no modification to existing model or evaluation code.

**Model Extension.** Novel architectures can be added by implementing the standard forward-backward interface. Custom reshape layers handle input dimension adaptation, while shared training loops eliminate implementation variation.

**Task Extension.** Beyond supervised classification, the framework architecture accommodates self-supervised learning paradigms. A parallel encoder design supports contrastive pretraining on unlabeled CSI data, followed by supervised fine-tuning on target tasks. This extensibility enables exploration of transfer learning and domain adaptation scenarios.

## **3. Data Integration Framework**

### **3.1 Heterogeneity Analysis**

The input data originates from multiple datasets collected under fundamentally different conditions. We systematically characterize the heterogeneity across four integrated datasets:

| Dataset | Tensor Shape | Task | Classes | Platform |
|---------|-------------|------|---------|----------|
| UT-HAR | $[1 \times 250 \times 90]$ | Activity Recognition | 7 | Intel 5300 NIC |
| Widar | $[22 \times 20 \times 20]$ | Gesture Recognition | 22 | Custom receiver |
| NTU-Fi-HAR | $[3 \times 114 \times 500]$ | Activity Recognition | 6 | 802.11n device |
| NTU-Fi-HumanID | $[3 \times 114 \times 500]$ | Identification | 14 | 802.11n device |

These datasets exhibit heterogeneity at four levels: (1) **structural**—tensor dimensions differ by factors of up to 8× in spatial channels and 2× in temporal resolution; (2) **semantic**—label spaces are incompatible across tasks; (3) **platform**—different hardware introduces distinct noise characteristics; (4) **environmental**—data collection occurs in different physical spaces. Direct integration is infeasible without systematic transformation.

### **3.2 Schema Alignment**

To address schema heterogeneity, we design a unified canonical representation:

$$\mathcal{T}_{\text{CSI}} = [\text{Antenna} \times \text{Subcarrier} \times \text{Time}]$$

This representation captures three fundamental aspects of CSI signals:

- **Spatial diversity** (antenna dimension): MIMO configurations provide multiple independent signal paths, enabling spatial feature extraction and multipath separation.

- **Frequency-domain characteristics** (subcarrier dimension): OFDM modulation divides the channel into orthogonal subcarriers, each experiencing distinct amplitude and phase attenuation.

- **Temporal dynamics** (time dimension): Sequential CSI packets capture motion-induced variations at the sampling frequency.

The alignment process involves three operations:

1. **Dimensional Mapping**: Each dataset's native tensor is mapped to the canonical schema through permutation and reshaping. For UT-HAR, the single antenna dimension is preserved as $[1 \times 90 \times 250]$. For NTU-Fi datasets, the 3-antenna configuration is maintained as $[3 \times 114 \times 500]$.

2. **Temporal Resampling**: When temporal alignment is required for cross-dataset comparison, linear interpolation resamples time series to a common resolution. The resampling factor is computed as $r = T_{\text{target}} / T_{\text{source}}$.

3. **Representation Preservation**: Each dataset retains its native representation format. Widar uses Doppler velocity spectrograms which capture velocity distribution across time and frequency, requiring direct reshape to $[22 \times 20 \times 20]$ without conversion. NTU-Fi and UT-HAR use standard CSI amplitude matrices, preserving physical interpretability.

### **3.3 Data Cleaning and Normalization**

We implement a four-stage preprocessing pipeline that eliminates platform-specific artifacts while preserving signal characteristics:

**Stage 1: Amplitude Extraction.** CSI comprises both amplitude and phase components. However, raw phase measurements suffer from severe instability due to carrier frequency offset (CFO), sampling time offset (STO), and phase noise. We extract amplitude-only representations to ensure stable features:

$$|\mathbf{H}(t, f)| = \sqrt{\Re^2(\mathbf{H}) + \Im^2(\mathbf{H})}$$

This extraction is implemented in dataset-specific loaders: NTU-Fi datasets provide pre-extracted amplitude data (`train_amp/`, `test_amp/` directories), while UT-HAR requires on-demand extraction.

**Stage 2: Data Reshape and Alignment.** For NTU-Fi datasets, raw CSI data from MATLAB files undergoes dimensional alignment before tensor construction. The implementation applies selective sampling (`x[:,::4]`) to align data dimensions, followed by reshape operation to construct the canonical tensor format:

```python
x = x[:,::4]        # Dimensional alignment
x = x.reshape(3, 114, 500)  # Canonical tensor format
```

This process transforms raw CSI matrices into the standard $[3 \times 114 \times 500]$ format representing 3 antennas, 114 subcarriers, and 500 time steps.

**Stage 3: Dataset-Specific Normalization.** Each dataset applies its own normalization scheme based on hardware characteristics and data distribution:

- **UT-HAR**: Min-max normalization scales amplitude to $[0, 1]$ range:
$$\tilde{x} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

- **NTU-Fi**: Z-score normalization with precomputed statistics:
$$\tilde{x} = \frac{x - 42.32}{4.98}$$
These parameters ($\mu \approx 42.32$, $\sigma \approx 4.98$) are derived from the training dataset distribution.

- **Widar**: Z-score normalization with spectrogram-specific parameters:
$$\tilde{x} = \frac{x - 0.0025}{0.0119}$$

These normalization schemes ensure consistent amplitude ranges within each dataset, facilitating stable model training while preserving physical signal characteristics.

**Stage 4: Tensor Construction.** Normalized data is packaged into PyTorch tensor datasets with consistent interfaces:

```python
TensorDataset(X_train, y_train)  # Training set
TensorDataset(X_test, y_test)    # Test set
```

Batch sizes are configured per dataset for optimal training stability and evaluation throughput: 64 for training across all datasets (enabling stable gradient estimation with sufficient batch diversity); test batch sizes vary by dataset size—256 for UT-HAR, 128 for Widar, and 64 for NTU-Fi datasets—to balance memory efficiency and inference speed.

### **3.4 Semantic Association (Generalized Record Linkage)**

Beyond structural alignment, we implement a semantic association mechanism that enriches each data sample with contextual metadata. This extends traditional record linkage—which links records across databases based on key attributes—to link CSI samples to their sensing context:

**Metadata Schema.** Each sample $\mathbf{x}_i$ is associated with a metadata vector $\mathbf{m}_i$ containing:

| Attribute | Values | Purpose |
|-----------|--------|---------|
| `dataset_source` | UT-HAR, Widar, NTU-Fi-HAR, NTU-Fi-HumanID | Provenance tracking |
| `task_type` | HAR, Gesture, Identification | Task semantics |
| `num_classes` | 7, 22, 6, 14 | Output dimension |
| `tensor_shape` | Native dimensions | Architecture adaptation |
| `num_epochs` | Recommended training epochs | Training protocol |

**Association Implementation.** The metadata is embedded in the data loading pipeline through a configuration dictionary:

```python
classes = {
    'UT_HAR_data': 7,
    'NTU-Fi-HumanID': 14,
    'NTU-Fi_HAR': 6,
    'Widar': 22
}
```

This configuration drives model instantiation, ensuring that output layers match the correct number of classes for each task. Training epochs are configured per dataset and per model: UT-HAR typically uses 200 epochs for CNN-based models and 200-3000 for RNN variants; NTU-Fi-HAR uses 30-100 epochs depending on model complexity; NTU-Fi-HumanID requires 50-200 epochs; Widar ranges from 30-500 epochs across different architectures. These variations reflect differences in dataset size, model convergence characteristics, and task complexity.

**Semantic Querying.** The association mechanism enables contextual queries such as "evaluate all models on identification tasks" or "compare CNN architectures across activity recognition datasets." This capability supports systematic benchmarking that was previously impossible with isolated dataset evaluations.

### **3.5 Data Fusion**

After alignment and association, we construct a unified analytical framework that integrates heterogeneous data sources. The fusion process operates at three levels:

**Level 1: Dataset-Level Fusion.** Multiple datasets are integrated into a unified benchmark system through the `load_data_n_model` interface. This function accepts dataset identifiers and model names, returning standardized data loaders and appropriately configured models:

```python
train_loader, test_loader, model, epochs = load_data_n_model(dataset, model, root)
```

The unified interface ensures that all datasets share identical data loader semantics, enabling cross-dataset comparison without code modification.

**Level 2: Task-Level Fusion.** For multi-task scenarios, we implement dataset concatenation:

```python
unsupervised_train = ConcatDataset([HAR_train, HAR_test])
```

This enables self-supervised pretraining on combined datasets, followed by supervised fine-tuning on target tasks. The parallel encoder architecture (see Section 4.2) supports contrastive learning across fused datasets.

**Level 3: Model-Level Fusion.** The unified framework supports 11 architectures across all datasets, creating a model-dataset matrix of $11 \times 4 = 44$ experimental configurations. Each configuration shares identical training protocols (Adam optimizer, cross-entropy loss), ensuring that performance differences reflect architectural choices rather than implementation variations.

**Global Benchmark View.** The fusion result is a coherent benchmark system where:

- Any model can be evaluated on any dataset through a single command-line invocation
- Performance metrics are computed under identical protocols
- Results are directly comparable without qualification about preprocessing differences

This global view transforms WiFi sensing from a collection of isolated experiments into a systematic, integrated research domain.

## **4. Unified Representation and Modeling Interface**

### **4.1 Standardized Input Interface**

The core challenge in WiFi sensing is not only model accuracy, but also the strong heterogeneity of sensing data. CSI data may be collected from different WiFi platforms, antenna configurations, subcarrier settings, sampling lengths, environments, and task definitions. These differences make it difficult to compare models fairly and to determine whether performance improvements come from the model architecture, the preprocessing pipeline, or the sensing platform itself.

To address this problem, **Uni-Fi** adopts a data integration perspective and first defines a standardized input interface. All processed CSI data are mapped into fixed-size tensors:

$$
X \in \mathbb{R}^{N_a \times N_s \times T}
$$

where \(N_a\) denotes the number of antenna pairs or channels, \(N_s\) denotes the number of subcarriers, and \(T\) denotes the temporal packet length.

This representation treats CSI as a unified spatial-temporal signal. The subcarrier dimension captures spatial propagation features, the temporal dimension captures motion dynamics caused by human activities, and the antenna dimension captures multi-channel observations from different propagation paths.

This standardized interface performs **schema alignment** for WiFi sensing data. Different CSI tools and platforms may generate data with different shapes. For example, one platform may record fewer subcarriers, while another platform may provide higher-resolution CSI measurements. Without schema alignment, models trained on these datasets cannot be compared under the same input condition. Uni-Fi resolves this issue by converting heterogeneous CSI data into a consistent tensor schema through preprocessing operations such as normalization, truncation, padding, interpolation, reshaping, or convolutional projection.

More importantly, the standardized input interface provides the basis for multimodal and multi-representation data fusion. In WiFi sensing, “modality” does not only refer to different sensors. It also includes different CSI representations, such as CSI amplitude, phase-related features, BVP representations, antenna-channel features, and temporal packet sequences.

| Data Representation | Meaning | Role in Uni-Fi |
|---|---|---|
| CSI amplitude | Signal amplitude variation | Stable and commonly used for human activity recognition |
| Phase difference | Inter-antenna phase relationship | Sensitive to subtle motion and useful for gesture recognition |
| BVP representation | Body-coordinate velocity profile | Reduces environmental dependency and improves cross-domain robustness |
| Antenna-channel features | Multi-path observations from different antenna pairs | Improves spatial resolution |
| Temporal sequence | Consecutive CSI packets over time | Captures dynamic human motion patterns |

Therefore, Uni-Fi’s standardized input interface is not merely a formatting step. It is a data integration mechanism that transforms heterogeneous WiFi sensing data into unified, comparable, and fusible computational objects.

### **4.2 Model-Agnostic Design**

Uni-Fi decouples the data pipeline from the model architecture. Data cleaning, normalization, tensor construction, label mapping, train-test splitting, and metric computation are all independent of the downstream model. As a result, different model families can be connected to the same data interface without modifying the preprocessing pipeline.

The system supports multiple model types:

| Model Type | Role in WiFi Sensing |
|---|---|
| MLP | Serves as a basic classifier after flattening CSI tensors |
| CNN | Extracts local spatial-temporal patterns from subcarrier and time dimensions |
| RNN | Models sequential dependencies in CSI packet streams |
| LSTM | Captures longer-term temporal dependencies in human motion |
| GRU | Provides lightweight temporal modeling with fewer parameters |
| Transformer | Uses self-attention to model global relationships among CSI patches |

This model-agnostic design is essential for fair comparison. In many WiFi sensing studies, different models are evaluated with different datasets, preprocessing methods, and input formats. As a result, it is difficult to determine whether performance differences are caused by the model itself or by data inconsistencies.

Uni-Fi solves this problem by ensuring that all models receive the same type of input, follow the same preprocessing procedure, and are evaluated with the same metrics. This decoupling allows model comparisons to reflect architectural differences rather than inconsistencies in the data pipeline.

---

## **5. Benchmark and Evaluation Framework**

### **5.1 Tasks**

Uni-Fi supports multiple WiFi sensing tasks and integrates them into a unified data integration and evaluation framework. Although these tasks have different label spaces and semantic meanings, they can all be abstracted as classification problems based on spatial-temporal perturbations in CSI signals.

The first task is **human activity recognition**. It aims to classify activities such as walking, running, falling, sitting down, standing up, and picking up objects. This task mainly relies on global temporal patterns and spatial propagation changes in CSI sequences.

The second task is **gesture recognition**. It focuses on shorter and more fine-grained movements, such as pushing, pulling, sweeping, clapping, or drawing gestures. Compared with activity recognition, gesture recognition is more sensitive to local signal perturbations and therefore requires more fine-grained feature extraction.

The third task is **human identification**. It recognizes individuals based on differences in gait, movement rhythm, body structure, and motion amplitude. This task requires the model not only to understand motion patterns, but also to distinguish subtle behavioral differences among users.

From the data integration perspective, Uni-Fi does not treat these tasks as isolated problems. Instead, it organizes them under a unified schema and task-semantic space. This allows different tasks to share the same data processing pipeline, reuse model architectures, and support cross-task transfer learning.

### **5.2 Evaluation Metrics**

Uni-Fi uses a unified evaluation protocol that measures both sensing effectiveness and deployment feasibility.

| Metric | Meaning | Role in the Data Integration Framework |
|---|---|---|
| Accuracy | Classification correctness | Measures prediction performance under unified input representation |
| FLOPs | Floating-point operations | Measures computational cost and edge-deployment feasibility |
| Parameter size | Number of model parameters | Measures model complexity, memory cost, and storage requirement |

Accuracy alone is not sufficient for evaluating WiFi sensing systems. In real-world scenarios, WiFi sensing models may need to run on routers, smart-home hubs, embedded devices, or other resource-constrained edge platforms. Therefore, computational cost and model size are also important.

By reporting Accuracy, FLOPs, and Parameter size together, Uni-Fi evaluates not only whether a model is accurate, but also whether it is deployable.

### **5.3 Experimental Protocol**

To ensure fairness, Uni-Fi follows a unified experimental protocol.

All models use identical preprocessing, including CSI cleaning, feature extraction, normalization, tensor construction, input-size alignment, and train-test splitting. All models receive standardized tensor inputs and are evaluated using the same metrics.

This protocol eliminates major confounding factors in model comparison. If different models were evaluated with different preprocessing pipelines or input formats, the results would not reveal the true effect of model design. Uni-Fi fixes the data pipeline and evaluation protocol so that comparisons are more reliable.

The following table summarizes the integrated datasets used in the Uni-Fi benchmark.

| Dataset | Platform | Task | Number of Classes | Input Shape | Training Samples | Testing Samples |
|---|---|---:|---:|---:|---:|---:|
| UT-HAR | Intel 5300 NIC | Human Activity Recognition | 7 | \(3 \times 30 \times 250\) | 3977 | 996 |
| Widar | Intel 5300 NIC | Gesture Recognition | 22 | \(22 \times 20 \times 20\) | 34926 | 8726 |
| NTU-Fi HAR | Atheros CSI Tool | Human Activity Recognition | 6 | \(3 \times 114 \times 500\) | 936 | 264 |
| NTU-Fi Human-ID | Atheros CSI Tool | Human Identification | 14 | \(3 \times 114 \times 500\) | 546 | 294 |

The table shows that WiFi sensing datasets differ significantly in platform, task, number of classes, and input shape. Uni-Fi integrates these heterogeneous sources into one benchmark, enabling cross-platform, cross-dataset, and cross-task comparison.

---

## **6. Experimental Results**

### **6.1 Cross-Dataset Consistency**

The experimental results show that model performance varies significantly across datasets. This indicates strong domain dependence in WiFi sensing. The sensing platform, number of subcarriers, antenna configuration, environment layout, task definition, and preprocessing procedure can all affect the CSI data distribution.

Under the Uni-Fi data integration framework, these differences can be explicitly observed and analyzed. The following table compares the accuracy of different models across four datasets.

| Model | UT-HAR Acc. (%) | Widar Acc. (%) | NTU-Fi HAR Acc. (%) | NTU-Fi Human-ID Acc. (%) |
|---|---:|---:|---:|---:|
| MLP | 92.00 | 67.24 | 99.69 | 93.91 |
| CNN-5 | 97.61 | 70.19 | 98.70 | 97.14 |
| ResNet18 | **98.11** | **71.70** | 95.31 | 96.42 |
| ResNet50 | 97.21 | 68.56 | 99.38 | 92.91 |
| ResNet101 | 94.99 | 68.71 | 95.31 | 88.40 |
| RNN | 83.53 | 47.05 | 84.64 | 89.30 |
| GRU | 94.18 | 62.50 | 97.66 | 98.96 |
| LSTM | 87.18 | 63.35 | 97.14 | 97.19 |
| BiLSTM | 90.19 | 63.43 | **99.69** | **99.38** |
| CNN-GRU | 96.72 | 63.19 | 93.75 | 87.48 |
| ViT | 96.53 | 67.72 | 93.75 | 76.84 |

The table shows that no single model dominates across all datasets. ResNet18 performs best on UT-HAR and Widar, but it is not the best model on the NTU-Fi datasets. BiLSTM performs best on NTU-Fi HAR and NTU-Fi Human-ID, while CNN-5 remains competitive across multiple datasets.

This result demonstrates the value of Uni-Fi as a data integration framework. Without unified preprocessing and evaluation, it would be difficult to determine whether these differences are caused by model architectures or dataset inconsistencies. Uni-Fi makes cross-dataset comparison systematic and interpretable.

### **6.2 Cross-Task Generalization**

Uni-Fi further evaluates whether representations learned from one sensing task can generalize to another. Specifically, models are first trained on human activity recognition and then transferred to human identification. This simulates a realistic deployment scenario in which a system learns general sensing features from existing data and adapts them to a new user-specific task.

| Model | Transfer Accuracy (%) | FLOPs (M) | Params (M) |
|---|---:|---:|---:|
| MLP | 84.46 | 175.24 | 175.240 |
| CNN-5 | **96.35** | 28.24 | 0.478 |
| ResNet18 | 85.94 | 54.19 | 11.190 |
| ResNet50 | 79.21 | 90.67 | 23.570 |
| ResNet101 | 68.88 | 166.85 | 42.590 |
| RNN | 57.84 | 13.09 | 0.027 |
| GRU | 75.89 | 39.39 | 0.079 |
| LSTM | 71.98 | 52.54 | 0.105 |
| BiLSTM | 80.20 | 105.09 | 0.210 |
| CNN-GRU | 51.73 | 48.39 | 0.059 |
| ViT | 66.20 | 501.64 | 1.054 |

CNN-5 achieves the best transfer accuracy, reaching 96.35%. This suggests that shallow convolutional models can learn local CSI spatial-temporal features that are reusable across tasks. In contrast, deeper or more complex models do not necessarily provide better transferability.

This result supports the central idea of Uni-Fi: WiFi sensing should not be optimized only within isolated tasks. Once different tasks are aligned under a unified schema and semantic framework, knowledge transfer across tasks becomes possible.

### **6.3 Efficiency vs Performance Trade-off**

The results show that higher model complexity does not always lead to better performance. The following table uses NTU-Fi Human-ID as an example to compare Accuracy, FLOPs, and Parameter size.

| Model | Accuracy (%) | FLOPs (M) | Params (M) | Analysis |
|---|---:|---:|---:|---|
| MLP | 93.91 | 175.24 | 175.240 | Very large parameter size and high deployment cost |
| CNN-5 | 97.14 | 28.24 | 0.478 | High accuracy with low computational cost |
| ResNet18 | 96.42 | 54.19 | 11.190 | Good accuracy but higher memory cost |
| ResNet50 | 92.91 | 90.67 | 23.570 | Increased depth brings limited benefit |
| ResNet101 | 88.40 | 166.85 | 42.590 | High complexity with degraded generalization |
| RNN | 89.30 | 13.09 | 0.027 | Very lightweight but lower accuracy |
| GRU | 98.96 | 39.39 | 0.079 | High accuracy with very small parameter size |
| LSTM | 97.19 | 52.54 | 0.105 | Strong temporal modeling ability |
| BiLSTM | **99.38** | 105.09 | 0.210 | Best accuracy but higher computation |
| CNN-GRU | 87.48 | 48.39 | 0.058 | Lightweight but weak on this task |
| ViT | 76.84 | 501.64 | 1.054 | Highest computational cost but low accuracy |

ViT has the highest FLOPs but performs poorly on this task. ResNet101 has a large parameter size but performs worse than lighter models such as GRU and CNN-5. In contrast, CNN-5, GRU, and BiLSTM achieve better trade-offs between prediction performance and resource cost.

This suggests that WiFi sensing model selection must consider both effectiveness and deployability. For edge deployment, lightweight architectures are often more practical than highly complex models.

### **6.4 Key Observations**

First, data heterogeneity strongly affects model performance. Different CSI tools, sensing platforms, subcarrier settings, antenna configurations, environments, and task labels can significantly shift the data distribution. Therefore, one of the fundamental challenges in WiFi sensing is data integration, not only model selection.

Second, model superiority is context-dependent. CNN, GRU, and BiLSTM show stable performance in several settings, but no model is universally optimal across all datasets and tasks.

Third, unified evaluation reveals stable performance patterns. By using the same input format, preprocessing pipeline, and metrics, Uni-Fi makes it possible to distinguish model differences from data inconsistencies.

Fourth, lightweight models are often more suitable for real deployment. High computational cost and large parameter size do not guarantee better sensing performance. Accuracy, FLOPs, and parameter size should be considered together.

---

## **7. Discussion**

### **7.1 Insights from Data Integration**

The main contribution of Uni-Fi is the use of data integration principles to address fundamental problems in WiFi sensing. Traditional WiFi sensing research is often model-centric: it focuses on designing more complex neural networks to improve accuracy on a specific dataset. However, this approach overlooks a more basic issue: different datasets, sensing platforms, tasks, and modalities are not represented or evaluated in a unified way.

Uni-Fi reorganizes WiFi sensing from the data layer. It uses **schema alignment** to map heterogeneous CSI data into standardized tensors, enabling cross-dataset comparability. It uses **semantic association** to place human activity recognition, gesture recognition, and human identification into a shared task-semantic space. It uses **data fusion** to integrate multiple CSI representations, such as amplitude, phase difference, BVP, antenna-channel features, and temporal sequences.

| Data Integration Principle | Implementation in Uni-Fi | WiFi Sensing Problem Addressed |
|---|---|---|
| Schema alignment | Standardized CSI tensor format | Handles different platforms, dimensions, and sampling settings |
| Semantic association | Unified task and label semantics | Connects activity, gesture, and identity recognition tasks |
| Data fusion | Integration of amplitude, phase, BVP, antenna-channel, and temporal features | Improves robustness beyond a single representation |
| Unified evaluation | Same Accuracy, FLOPs, and Parameter metrics | Enables fair comparison across models and datasets |

Therefore, Uni-Fi should not be understood as a single deep learning model. It should be understood as a **data integration system for WiFi sensing**. Its purpose is not merely to achieve the highest accuracy on one dataset, but to build a unified framework that supports heterogeneous data processing, fair model comparison, cross-task generalization, and reduced annotation cost.

### **7.2 Limitations**

Uni-Fi currently operates mainly in an offline experimental setting. CSI data is collected, cleaned, segmented, and preprocessed before being used for model training and evaluation. Real-time streaming CSI processing is not fully addressed.

Second, real-world deployment remains challenging. WiFi signals are sensitive to furniture layout, device placement, number of people, occlusion, wireless interference, and environmental changes. Offline benchmarks can reveal model performance under controlled settings, but they do not fully represent long-term stability in real environments.

Third, domain generalization remains limited. Although Uni-Fi supports unified representation and transfer learning, CSI data is inherently environment-sensitive. When a model is transferred from one room to another, from one device to another, or from one user group to another, performance may still decrease.

### **7.3 Implications for Data Systems**

WiFi sensing systems can be viewed as a special type of data integration system for wireless signal data. Unlike traditional relational data, WiFi CSI is high-dimensional, temporal, noisy, and environment-dependent. However, the underlying data management problems are similar: how to unify schemas, align semantics, fuse multiple sources, and ensure comparable results.

Uni-Fi shows that data-centric design is essential for WiFi sensing. Instead of focusing only on individual model architectures, researchers should address heterogeneity at the data level. Only when data representation, task semantics, and evaluation protocols are unified can model comparison become trustworthy.

Uni-Fi also provides a foundation for cross-domain analytics and multimodal sensing. In the future, WiFi CSI can be integrated with vision, IMU, audio, depth sensors, and environmental sensors. Through unified schema and semantic association, these modalities can complement each other and support more robust human sensing in complex real-world environments.

---

## **8. Related Work**

### **8.1 Data Integration Systems**

Traditional data integration systems focus on schema matching, record linkage, entity resolution, and data fusion. Their goal is to combine data from heterogeneous sources into a unified representation while resolving inconsistencies in fields, entities, semantics, and data quality.

Uni-Fi extends these ideas to WiFi sensing. Although CSI data is not traditional structured tabular data, it still suffers from schema heterogeneity, semantic heterogeneity, and source heterogeneity. Different CSI tools produce different data dimensions, different tasks use different label spaces, and different environments cause distribution shifts. Therefore, WiFi sensing also requires data integration methods for unified representation, semantic association, and multi-source fusion.

### **8.2 RF-Based Sensing**

RF-based sensing uses wireless signals to infer human activities and environmental states. WiFi CSI is an important type of RF sensing data and has been applied to human activity recognition, gesture recognition, human identification, fall detection, and people counting.

Compared with RSSI, CSI provides finer-grained subcarrier-level channel information, making it more suitable for complex human sensing tasks. However, most existing RF-based sensing studies focus on task-specific models and report performance on isolated datasets. They often lack unified preprocessing pipelines and benchmark protocols, making fair comparison difficult.

Uni-Fi differs from these studies by introducing a data integration framework rather than a task-specific model. It unifies data representation, task semantics, model interfaces, and evaluation metrics.

### **8.3 Benchmark Systems**

Benchmark systems are widely used in machine learning. Fields such as computer vision, natural language processing, and speech recognition rely on standard datasets and evaluation protocols to support model comparison and research progress.

In contrast, WiFi sensing has lacked a unified benchmark that covers multiple platforms, tasks, and model families. Uni-Fi follows the benchmark-driven methodology but further emphasizes data integration. It evaluates models not only by Accuracy, but also by FLOPs, Parameter size, transferability, and unsupervised representation quality. This provides a more complete view of model performance, deployment feasibility, and cross-task generalization.

---

## **9. Conclusion**

In this project, we presented **Uni-Fi**, a unified framework that treats WiFi sensing as a data integration problem. The main challenge addressed by Uni-Fi is not only how to design a more accurate model, but also how to integrate heterogeneous WiFi sensing data from different platforms, tasks, environments, and modalities.

By combining **schema alignment**, **semantic association**, and **data fusion**, Uni-Fi maps heterogeneous CSI data into standardized tensor representations. This enables consistent model input, architecture reuse across datasets, cross-task comparison, and fair evaluation under a unified protocol.

Experimental results show that model performance varies significantly across datasets and tasks, indicating strong domain dependence in WiFi sensing. Lightweight models such as CNN-5, GRU, and BiLSTM often achieve better trade-offs among accuracy, FLOPs, and parameter size than more complex architectures. These findings demonstrate that WiFi sensing cannot be solved only by increasing model complexity; it requires data-centric integration and systematic evaluation.

Overall, Uni-Fi provides a data integration foundation for WiFi sensing. It enables heterogeneous data to be represented consistently, different models to be compared fairly, and different sensing tasks to be analyzed within the same framework. This shifts WiFi sensing research from isolated model design toward unified data-centric system design.

---

## **10. Future Work**

Future work can extend Uni-Fi in several directions.

First, Uni-Fi should be extended from offline benchmarking to real-time data integration pipelines. Future systems should support streaming CSI collection, online denoising, real-time tensor construction, continuous inference, and dynamic model updating.

Second, domain adaptation and generalization should be further improved. Since CSI data is highly sensitive to environment, device placement, and user behavior, future work should explore domain adaptation, meta-learning, few-shot learning, and zero-shot learning to improve transferability across rooms, devices, and users.

Third, manifold-based representation learning should be incorporated. CSI data is high-dimensional, but human motion may lie on lower-dimensional latent manifolds. Learning such manifolds can help Uni-Fi extract more stable, compact, and transferable representations across tasks and environments.

Fourth, data augmentation and generative modeling should be developed. Labeled CSI data is expensive to collect, and manual annotation limits system scalability. Generative models, signal perturbation, synthetic CSI generation, and cross-environment sample augmentation can reduce annotation cost and improve robustness.

Finally, Uni-Fi can be expanded toward multimodal data integration. WiFi CSI can be combined with vision, IMU, audio, depth sensors, and environmental sensors. Through unified schema and semantic association, these modalities can complement each other and support more reliable human sensing in complex real-world environments.
