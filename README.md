## Transformer-Based Text Summarization Project

This project implements a sequence-to-sequence Transformer model for abstractive text summarization. The model is built using PyTorch and trained from scratch on a news summarization dataset. The system includes training, evaluation using ROUGE metrics, and visualization of training curves. GPU acceleration was used through Google Colab to improve computational efficiency.

1. Environment Setup

To run this project locally, I created a virtual environment to manage dependencies. To create a virtual environment by running python -m venv transformer_env. After creation, activate the environment.  use transformer_env\Scripts\activate.

Once the virtual environment is activated, I installed the required dependencies. First, installing the core deep learning and NLP libraries using pip install torch torchvision transformers datasets tokenizers. Then I installed additional supporting libraries using pip install numpy matplotlib tqdm pandas scikit-learn. Finally, install the evaluation and NLP utilities using pip install rouge-score nltk.
To verify that the installation is successful, run small test commands in the terminal. For example, run python -c "import torch; print('PyTorch ready!')" to confirm PyTorch is installed correctly. Similar commands can be used to verify the Transformers and Datasets libraries.

2. Running in Google Colab

Because Transformer models are computationally intensive, training was performed using Google Colab with GPU acceleration. To use a GPU in Colab, open the Runtime menu, select “Change runtime type,” and choose GPU as the hardware accelerator. After enabling GPU support,  I uploaded the files (all .py files) manually from there. Once the files are available in the runtime environment, training and evaluation scripts can be executed directly.

3. Training the Model

To train the model,  I ran the command !python train.py. The training script loads the dataset, initializes the Transformer encoder–decoder architecture, and trains the model for multiple epochs using teacher forcing. During training, both training loss and validation loss are computed at each epoch, along with perplexity as a measure of prediction uncertainty. As training progresses, the loss values gradually decrease, indicating that the model is learning token-level patterns. However, perplexity remains relatively high, suggesting that the model struggles to generate coherent summaries when operating autoregressively. The training process also records metrics that can later be used for visualization.

4. Evaluating the Model

After training is complete, evaluation can be performed by running !python evaluate.py. The evaluation script generates summaries on the validation or test set and computes ROUGE-1, ROUGE-2, and ROUGE-L scores. These metrics measure unigram overlap, bigram overlap, and longest common subsequence similarity between generated summaries and reference summaries. The model’s ROUGE scores are significantly lower than the baseline system when the sequence-to-sequence Transformer model is used. But but when using the Hugging Face pretrained models, such as t5-small, the ROUGE scores improve dramatically. This is because these models are already trained on massive text corpora and have learned general language representations, allowing them to generate coherent and contextually relevant summaries even with limited fine-tuning data. Fine-tuning these pretrained models requires fewer epochs, lower learning rates, and less training data to achieve competitive performance compared to training a Transformer from scratch. In addition, qualitative inspection of generated summaries shows repetitive tokens and incoherent phrases, indicating limitations in convergence and generalization.

5. Plotting Training Curves

To visualize model performance across epochs, run python plot_training_curves.py. This script generates plots of training loss, validation loss, and validation perplexity over time. The curves show a steady decline in loss but relatively high perplexity values, highlighting incomplete convergence. The generated plot is saved as an image file.

6. Training Strategy

The model uses teacher forcing during training. In this approach, the decoder receives the correct ground-truth token from the previous time step rather than its own predicted token. This strategy stabilizes training and accelerates convergence. However, during inference, the model must rely on its own predictions, which can lead to compounding errors. This difference between training and inference contributes to exposure bias and affects summary quality.

7. Observed Challenges

Several challenges were encountered during implementation. Training from scratch required careful hyperparameter tuning, including learning rate selection and sequence length management. Memory limitations required reducing batch size when running on GPU. Additionally, repetitive token generation suggested potential tokenization or decoding instability. Despite decreasing loss values, evaluation metrics remained low, highlighting the difficulty of training summarization models without large-scale pretraining.
