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

All processed data are mapped to fixed-size tensors, enabling:

- Consistent model input
- Architecture reuse across datasets

### **4.2 Model-Agnostic Design**

The system supports multiple model types without modifying the data pipeline:

- MLP
- CNN
- RNN (LSTM, GRU)
- Transformer

This decoupling ensures that comparisons reflect model differences rather than data inconsistencies.

## **5. Benchmark and Evaluation Framework**

### **5.1 Tasks**

The framework supports multiple sensing tasks:

- Human activity recognition
- Gesture recognition
- Human identification

### **5.2 Evaluation Metrics**

We use a unified evaluation protocol:

- **Accuracy**: prediction performance
- **FLOPs**: computational cost
- **Parameter size**: model complexity

These metrics capture both effectiveness and deployability.

### **5.3 Experimental Protocol**

To ensure fairness:

- All models use identical preprocessing
- Input formats are standardized
- Evaluation metrics are consistent

This eliminates confounding factors in comparison.

## **6. Experimental Results**

### **6.1 Cross-Dataset Consistency**

Results show that model performance varies significantly across datasets, highlighting strong domain dependence. However, some models exhibit stable performance across multiple datasets, indicating better generalization.

### **6.2 Cross-Task Generalization**

Different models show varying transferability between tasks. Lightweight architectures often demonstrate stronger generalization compared to deeper models.

### **6.3 Efficiency vs Performance Trade-off**

We observe that higher model complexity does not always lead to better performance. Efficient models can achieve competitive accuracy with significantly lower computational cost.

### **6.4 Key Observations**

- Data heterogeneity strongly impacts performance
- Model superiority is context-dependent
- Unified evaluation reveals stable performance patterns

## **7. Discussion**

### **7.1 Insights from Data Integration**

This work demonstrates that:

- **Schema alignment** enables cross-dataset comparability
- **Semantic association** enables contextual reasoning
- **Data fusion** enables unified benchmarking

### **7.2 Limitations**

- The system operates in an offline setting
- Real-time deployment is not addressed
- Domain generalization remains limited

### **7.3 Implications for Data Systems**

WiFi sensing systems can be viewed as **data integration systems**:

- They require unified representations across heterogeneous sources
- They benefit from data-centric design principles
- They enable new forms of cross-domain analytics

## **8. Related Work**

### **8.1 Data Integration Systems**

Prior work focuses on schema matching, record linkage, and data fusion for structured data.

### **8.2 RF-Based Sensing**

Existing systems apply machine learning to CSI data but lack unified frameworks.

### **8.3 Benchmark Systems**

Benchmarking is widely used in ML, but integration across heterogeneous sensing datasets remains limited.

## **9. Conclusion**

In this project, we presented a unified framework that treats WiFi sensing as a data integration problem. By combining schema alignment, semantic association, and data fusion, we enable consistent representation and fair evaluation across heterogeneous datasets and tasks. This data-centric approach provides a foundation for systematic analysis and future research in sensing systems.

## **10. Future Work**

Future directions include:

- Real-time data integration pipelines
- Domain adaptation and generalization
- Manifold-based representation learning
- Data augmentation and generative modeling