export type Label = 'benign' | 'injection'

export interface ApiInfo {
  name: string
  version: string
  description: string
  documentation: string
  health: string
}

export interface Health {
  status: string
  model_loaded: boolean
  model_version: string
  uptime_seconds: number
  timestamp: string
}

export interface Prediction {
  label: Label
  injection_score: number
  threshold: number
  model_version: string
  processing_time_ms: number
}

export interface Contribution {
  feature: string
  tfidf_weight: number
  coefficient: number
  contribution: number
  direction: Label
}

export interface Explanation extends Prediction {
  intercept: number
  logit: number
  total_features: number
  injection_features: Contribution[]
  benign_features: Contribution[]
}

export interface BatchPrediction {
  model_version: string
  threshold: number
  results: Array<Pick<Prediction, 'label' | 'injection_score'> & { index: number }>
  summary: {
    total_prompts: number
    benign_count: number
    injection_count: number
    injection_rate: number
    average_injection_score: number
    total_processing_time_ms: number
    average_processing_time_ms: number
  }
}

export interface ModelInfo {
  name: string
  version: string
  classifier: string
  decision_threshold: number
  classes: string[]
  training_samples: number
  training_distribution: Record<Label, number>
  features: {
    method: string
    feature_count: number
    ngram_range: [number, number]
    lowercase: boolean
    normalization: string
  }
  model_size_bytes: number
  max_input_length: number
  max_batch_size: number
}

export interface DatasetEvaluation {
  source: string
  samples: number
  metrics: Record<
    'accuracy' | 'precision' | 'recall' | 'f1_score' | 'roc_auc' |
    'average_precision' | 'false_positive_rate' | 'false_negative_rate', number
  >
  confusion_matrix: Record<
    'true_negatives' | 'false_positives' | 'false_negatives' | 'true_positives', number
  >
}

export interface ModelMetrics {
  model_name: string
  model_version: string
  evaluation_type: 'held_out_test'
  decision_threshold: number
  overall: DatasetEvaluation
  datasets: DatasetEvaluation[]
}
