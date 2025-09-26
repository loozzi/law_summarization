# Plan: Creating a Summarization Dataset for Vietnamese Legal Documents to Fine-Tune SLMs

This plan outlines the process of using Large Language Models (LLMs) to generate a high-quality dataset for summarizing Vietnamese legal documents, which will then be used to fine-tune more efficient Small Language Models (SLMs).

## Phase 1: Data Collection & Preprocessing

**Objective:** To gather a comprehensive and clean corpus of Vietnamese legal documents.

1.  **Identify Data Sources:**
    *   **Official Portals:**
        *   [Cơ sở dữ liệu quốc gia về Văn bản quy phạm pháp luật](http://vbpl.vn/): The primary source for official legal texts.
    *   **Legal Tech Websites:**
        *   `Thư Viện Pháp Luật`
        *   `LuatVietnam`
    *   **Open-Source Projects (GitHub):**
        *   Search for existing repositories that have already scraped Vietnamese laws to leverage their work.

2.  **Data Crawling:**
    *   Develop Python scripts using libraries like `Scrapy` or `BeautifulSoup`.
    *   Extract not only the main text but also critical metadata:
        *   Document ID (Số hiệu văn bản)
        *   Document Type (Loại văn bản: Luật, Nghị định, Thông tư)
        *   Issuing Agency (Cơ quan ban hành)
        *   Effective Date (Ngày có hiệu lực)
        *   Source URL

3.  **Data Cleaning and Preprocessing:**
    *   **Remove Noise:** Eliminate HTML tags, headers, footers, advertisements, and irrelevant navigation elements.
    *   **Standardize Format:** Convert all text to a consistent format (e.g., plain text, Markdown) and ensure UTF-8 encoding.
    *   **Segment Documents:** Break down long documents into smaller, logical chunks (e.g., by chapter, section, or article - *Chương, Mục, Điều*). This is crucial for fitting within the context window of the models.

## Phase 2: Dataset Schema Design

**Objective:** To create a structured and consistent format for the dataset that is ideal for training.

1.  **Define Schema:**
    *   Use a JSON or JSONL format for flexibility and ease of use.
    *   Each entry in the dataset will be a JSON object representing one document or a segment of a document.

2.  **Proposed JSON Schema:**
    ```json
    {
      "id": "unique_document_or_chunk_id",
      "source_url": "url_of_the_original_document",
      "metadata": {
        "doc_id_number": "Số 80/2014/QH13",
        "doc_type": "Luật",
        "title": "Luật Bảo vệ môi trường",
        "issuing_agency": "Quốc hội",
        "effective_date": "2015-01-01"
      },
      "original_text": "Full text of the legal document or a specific article/section...",
      "summary": "Placeholder for the LLM-generated summary."
    }
    ```

## Phase 3: Generating Summaries with LLMs

**Objective:** To use a state-of-the-art LLM to create high-quality, accurate summaries for the collected legal texts.

1.  **Select a Capable LLM:**
    *   **Primary Candidates:**
        *   **GPT-4/GPT-4o:** Known for its strong reasoning and language understanding capabilities.
        *   **Claude 3 Opus:** Another top-tier model with a large context window, suitable for long legal documents.
    *   **Considerations:** Choose a model with a robust API, good performance in Vietnamese, and a low rate of "hallucination."

2.  **Develop a Prompting Strategy (Prompt Engineering):**
    *   Design a clear and detailed prompt that guides the LLM to produce the desired summary style.
    *   **Example Prompt Template:**
        ```
        **Role:** You are an expert legal assistant specializing in Vietnamese law.
        **Task:** Summarize the following legal text.
        **Instructions:**
        1.  Identify and state the main purpose of the document.
        2.  List the key regulations, rights, and obligations for the primary subjects.
        3.  Focus on the core legal points and omit procedural or boilerplate language.
        4.  The summary must be accurate, concise, and written in clear, professional Vietnamese.

        **Legal Text:**
        ---
        {original_text}
        ---
        **Summary:**
        ```

3.  **Automate Summary Generation:**
    *   Write a script to iterate through the preprocessed data.
    *   For each `original_text`, send an API request to the chosen LLM with the designed prompt.
    *   Store the generated `summary` back into the corresponding JSON object.

4.  **Quality Control:**
    *   Manually review a random sample of the generated summaries to check for accuracy, coherence, and factual correctness.
    *   Refine the prompt and regenerate summaries if the quality is not satisfactory.

## Phase 4: SLM Selection and Fine-Tuning Strategy

**Objective:** To choose an appropriate SLM and an efficient fine-tuning method.

1.  **Select a Small Language Model (SLM):**
    *   **Criteria:**
        *   Small parameter count (< 7 billion).
        *   Good baseline performance in Vietnamese or multilingual capabilities.
        *   An open-source license that permits fine-tuning and deployment.
    *   **Potential Candidates:**
        *   **Qwen2 (e.g., 1.5B, 7B):** Strong multilingual models from Alibaba.
        *   **Phi-3 (Microsoft):** High-performing small models.
        *   **Llama 3 (8B):** An excellent and widely supported open model.

2.  **Choose a Fine-tuning Technique:**
    *   **LoRA (Low-Rank Adaptation):** The recommended approach. It is parameter-efficient, significantly reducing computational requirements compared to full fine-tuning.
    *   **QLoRA (Quantized LoRA):** An even more memory-efficient version of LoRA, allowing fine-tuning of larger models on consumer-grade GPUs.

## Phase 5: Implementation, Fine-Tuning, and Evaluation

**Objective:** To train the selected SLM on the generated dataset and evaluate its performance.

1.  **Prepare the Environment:**
    *   Use a platform with GPU access like Google Colab, Kaggle, or a cloud VM (GCP, AWS).
    *   Install necessary Python libraries: `transformers`, `peft` (for LoRA), `trl`, `bitsandbytes` (for QLoRA), and `torch`.

2.  **Conduct Fine-tuning:**
    *   Load the base SLM and its tokenizer from Hugging Face.
    *   Load the prepared JSONL dataset.
    *   Configure the LoRA/QLoRA settings (`LoraConfig`).
    *   Use the `SFTTrainer` from the `trl` library to manage the supervised fine-tuning process.
    *   Train the model for a set number of epochs, monitoring the loss to prevent overfitting.

3.  **Evaluate the Fine-tuned SLM:**
    *   **Split Data:** Ensure you have a separate test set (e.g., 10% of the data) that was not used during training.
    *   **Quantitative Metrics:**
        *   **ROUGE:** Calculate ROUGE-1, ROUGE-2, and ROUGE-L scores to measure the overlap between the model-generated summaries and the LLM-generated reference summaries.
    *   **Qualitative Evaluation:**
        *   Perform a manual review of the summaries generated by the fine-tuned SLM.
        *   Assess for:
            *   **Factual Accuracy:** Does the summary correctly represent the source text?
            *   **Coherence:** Is the summary well-written and easy to understand?
            *   **Completeness:** Does it capture the most critical legal points?

4.  **Iterate and Deploy:**
    *   Based on evaluation results, you may need to adjust fine-tuning hyperparameters, augment the dataset, or refine the generation prompts.
    *   Once satisfied, merge the LoRA adapters with the base model and save the final fine-tuned model for inference and deployment.
