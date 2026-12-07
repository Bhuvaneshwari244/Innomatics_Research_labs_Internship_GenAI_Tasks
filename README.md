# 🚀 Innomatics Research Labs – Generative AI & NLP Internship

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Generative AI](https://img.shields.io/badge/Generative%20AI-LangChain-green)
![NLP](https://img.shields.io/badge/Domain-NLP%20%7C%20GenAI-purple)
![Jupyter](https://img.shields.io/badge/Environment-Jupyter%20Notebook-orange?logo=jupyter)
![Status](https://img.shields.io/badge/Status-Learning%20%26%20Projects-success)

## 📌 About This Repository

This repository contains assignments, practical implementations, technical learning activities, and projects completed as part of my **Data Science and Artificial Intelligence Internship at Innomatics Research Labs**.

The work focuses on two connected areas of Artificial Intelligence:

- **Natural Language Processing (NLP):** Enabling computers to understand, process, and analyze human language.
- **Generative Artificial Intelligence (GenAI):** Building applications that use Large Language Models (LLMs), prompt engineering, and frameworks such as LangChain.

The repository demonstrates my learning journey from traditional NLP techniques to modular LLM-powered applications.

---

## 📚 Table of Contents

1. [Introduction to Artificial Intelligence](#-introduction-to-artificial-intelligence)
2. [Natural Language Processing](#-phase-1-natural-language-processing-nlp)
3. [Generative AI](#-phase-2-generative-artificial-intelligence-genai)
4. [Projects and Assignments](#-projects-and-assignments)
5. [Technologies and Libraries](#-technologies-and-libraries)
6. [Installation and Setup](#-installation-and-setup)
7. [Key Concepts Learned](#-key-concepts-learned)
8. [Learning Outcomes](#-learning-outcomes)
9. [Repository Structure](#-repository-structure)

---

## 🤖 Introduction to Artificial Intelligence

Artificial Intelligence (AI) is a branch of computer science that focuses on developing systems capable of performing tasks that typically require human intelligence.

Examples include:

- Understanding human language
- Recognizing images and speech
- Generating text and other content
- Answering questions
- Making predictions and recommendations

### AI, Machine Learning, Deep Learning, NLP and GenAI

| Concept | Description |
|---|---|
| Artificial Intelligence | Broad field of creating intelligent machines |
| Machine Learning | Enables systems to learn patterns from data |
| Deep Learning | Uses multi-layer neural networks to learn complex patterns |
| NLP | Enables computers to understand and process human language |
| Generative AI | Generates new content using learned patterns |
| Large Language Models | Models trained on large amounts of text to understand and generate language |

---

# 📝 Phase 1: Natural Language Processing (NLP)

## What is NLP?

Natural Language Processing is a field of Artificial Intelligence that enables computers to understand, interpret, process, and generate human language.

NLP is used in:

- Chatbots and virtual assistants
- Sentiment analysis
- Language translation
- Text classification
- Named Entity Recognition
- Search engines
- Document processing

### Important NLP Concepts

| Concept | Explanation |
|---|---|
| Tokenization | Splitting text into smaller units called tokens |
| Part-of-Speech Tagging | Identifying grammatical categories such as nouns, verbs, and adjectives |
| Named Entity Recognition | Identifying names, locations, organizations, and other entities |
| Chunking | Grouping related words into meaningful phrases |
| Sequence Labeling | Assigning a label to each token in a sequence |
| Lemmatization | Converting words into their base dictionary form |
| Stemming | Reducing words to their root form |

## 1. Token Classification – POS Tagging and Chunking

**Notebook:** `Task5_Token_Classification.ipynb`

### Objective

To understand the grammatical structure of sentences by assigning labels to individual tokens and identifying meaningful phrase groups.

### Dataset

- CoNLL-2003 dataset
- A subset was used for local processing.

### Model

`distilbert-base-uncased`

DistilBERT is a smaller and faster Transformer-based language model derived from BERT. It retains many of BERT's language-understanding capabilities while reducing model size.

### Tasks Implemented

- Token classification using a pretrained Transformer model.
- Part-of-Speech (POS) tagging.
- Chunking to identify phrase structures such as noun phrases and verb phrases.
- Alignment of subword tokens with original dataset labels.
- Use of `-100` label masking to exclude special or non-target tokens from loss calculation.
- Model evaluation using the `seqeval` library.

### Understanding Token Classification

Token classification is a sequence-labeling task in which a model predicts a category for each token in a sentence.

Example:

| Token | Predicted Category |
|---|---|
| Bhuvaneshwari | Proper Noun |
| is | Verb |
| learning | Verb |
| NLP | Noun |

### Evaluation Metrics

- **Precision:** Measures how many predicted labels are correct.
- **Recall:** Measures how many actual labels are identified correctly.
- **F1-score:** Harmonic mean of precision and recall.

The `seqeval` library is useful for evaluating structured sequence-labeling tasks such as Named Entity Recognition and token classification.

### Technical Blog

The repository includes a `Blog` folder for technical writing and learning documentation related to NLP and token classification.

---

# 🧠 Phase 2: Generative Artificial Intelligence (GenAI)

## What is Generative AI?

Generative AI is a branch of Artificial Intelligence that creates new content based on patterns learned from training data.

It can generate:

- Text and conversations
- Code
- Images
- Summaries
- Question-and-answer responses
- Structured content

Examples of applications include AI assistants, document summarization, automated content generation, and intelligent recruitment systems.

## 2. Mastering LangChain Prompt Templates

**Notebook:** `Task1_GenAI_Prompt_Templates.ipynb`

### Objective

To learn how to create dynamic, reusable, and structured prompts using the LangChain framework instead of relying on hardcoded prompts.

### What is Prompt Engineering?

Prompt Engineering is the process of designing and structuring instructions given to a Large Language Model to obtain relevant and useful responses.

A prompt generally contains:

- Role or context
- Instructions
- Input information
- Constraints
- Expected output format

### What is LangChain?

LangChain is a framework used to develop applications powered by Large Language Models.

It helps developers organize prompts, connect models, build chains, integrate external data, and create more structured LLM applications.

### Key Implementations

**1. PromptTemplate**

`PromptTemplate` is used to create reusable prompts with dynamic input variables.

Example:

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template(
    "Explain {topic} in simple terms."
)

formatted_prompt = prompt.format(topic="Generative AI")

print(formatted_prompt)
```

**2. ChatPromptTemplate**

`ChatPromptTemplate` creates structured conversations using different message roles.

Common roles:

- System: Defines the assistant's behavior and instructions.
- Human: Represents the user's input.
- AI: Represents the assistant's response.

Example:

```python
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI tutor."),
    ("human", "Explain {topic} with an example.")
])

messages = chat_prompt.format_messages(
    topic="Machine Learning"
)

print(messages)
```

**3. Dynamic Input Validation**

A validation function was implemented to handle invalid user configurations and fall back to safe default values.

Why validation matters:

- Prevents invalid inputs from entering the prompt pipeline.
- Improves reliability.
- Maintains consistent prompt formatting.
- Reduces unexpected application behavior.

**4. Prompt Generator Application**

A unified prompt-generation workflow was implemented:

```text
User Input
    ↓
Input Validation
    ↓
Style Selection
    ↓
Prompt Formatting
    ↓
Generated Prompt
```

### Key Learning

- Reusable prompt design
- Dynamic input variables
- Structured chat messages
- Input validation
- Modular prompt-generation workflows

## 3. AI Resume Screening System with LangChain and LangSmith

**Notebook:** `Task3_Resume_Screener.ipynb`

### Objective

To develop an AI-powered recruitment workflow that extracts information from candidate resumes and evaluates how well candidates match a given Job Description (JD).

### Problem Statement

Recruiters may receive a large number of resumes for a single job opening. Manually comparing every resume against the job requirements can be time-consuming.

An AI-powered resume screening system can help organize candidate information and evaluate relevance against job requirements.

### Technologies Used

- LangChain
- LangSmith
- Hugging Face
- Python
- Large Language Models

### Workflow

```text
Candidate Resume
       +
Job Description
       ↓
Information Extraction
       ↓
Resume and Job Requirement Analysis
       ↓
Candidate Evaluation
       ↓
Match Score / Screening Output
       ↓
Tracing and Monitoring
```

### Key Implementations

**1. Modular LCEL Pipelines**

LCEL stands for LangChain Expression Language.

It provides a way to compose LangChain components into reusable processing pipelines.

The project implemented separate:

- `extraction_chain`
- `scoring_chain`

Separating these components makes the application easier to understand, maintain, test, and debug.

**2. Prompt Engineering and Guardrails**

The resume evaluation workflow included instructions such as:

> Do NOT assume skills not present.

This is an important safeguard because an AI model should not invent qualifications or experience that are not supported by the resume.

Prompt guardrails help improve consistency and reduce unsupported outputs.

**3. Candidate Evaluation**

The system was tested using different candidate profiles:

- Strong candidate
- Average candidate
- Weak candidate

This helps examine how the screening workflow responds to different levels of alignment with the job description.

**4. LangSmith Tracing and Debugging**

LangSmith is a platform used to trace, debug, test, and monitor LLM applications.

The project integrated LangSmith for pipeline observability.

Key activities included:

- Adding LangSmith tags.
- Inspecting execution traces.
- Debugging prompt logic through the Playground UI.
- Tracking LLM latency.
- Monitoring token usage.
- Comparing outputs for different candidate profiles.

### Why LangSmith Matters

LLM applications can involve multiple prompts, model calls, and processing steps. When an output is incorrect, tracing helps identify where the issue occurred.

LangSmith makes it easier to inspect individual execution steps and understand application behavior.

### Important Consideration

AI-generated candidate scores should support—not replace—human recruitment decisions. Resume screening systems should be reviewed for accuracy, fairness, privacy, and potential bias.

---

# 📂 Projects and Assignments

| Project / Assignment | Main Concepts | Notebook / Location |
|---|---|---|
| Token Classification | POS Tagging, Chunking, Transformers | `Task5_Token_Classification.ipynb` |
| LangChain Prompt Templates | PromptTemplate, ChatPromptTemplate, Validation | `Task1_GenAI_Prompt_Templates.ipynb` |
| AI Resume Screening System | LangChain, LCEL, Prompt Guardrails, LangSmith | `Task3_Resume_Screener.ipynb` |
| NLP Technical Blog | NLP concepts and implementations | `Blog/` |
| Final Project | Project work and implementation | `Final project/` |

*The repository also contains separate `Task1` and `Task3` folders. Refer to the notebooks and files inside those folders for the corresponding implementation details.*

---

# 🛠️ Technologies and Libraries

## Programming and Development

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Interactive development and experimentation |
| Git | Version control |
| GitHub | Project hosting and documentation |

## NLP and Deep Learning

| Library | Purpose |
|---|---|
| PyTorch (`torch`) | Deep learning model development |
| Transformers | Pretrained Transformer models |
| Datasets | Dataset loading and processing |
| Evaluate | Model evaluation |
| seqeval | Sequence-labeling evaluation |
| spaCy | NLP processing and linguistic analysis |

## Generative AI

| Library / Platform | Purpose |
|---|---|
| LangChain | Building LLM-powered applications |
| langchain-core | Core LangChain components |
| langchain-huggingface | Hugging Face integration |
| LangSmith | Tracing, debugging, and monitoring LLM applications |
| Hugging Face | Pretrained models and NLP resources |

---

# ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_labs_Internship_GenAI_Tasks.git
```

### 2. Navigate to the Project

```bash
cd Innomatics_Research_labs_Internship_GenAI_Tasks
```

### 3. Create a Virtual Environment

```bash
python -m venv env
```

Activate it on Windows:

```bash
env\Scripts\activate
```

### 4. Install Required Libraries

Install the libraries required for the relevant notebook:

```bash
pip install pandas numpy jupyter
pip install torch transformers datasets evaluate seqeval spacy
pip install langchain langchain-core langchain-huggingface langsmith
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the required notebook and execute the cells in sequence.

**Note:** Some projects may require additional model downloads, Hugging Face configuration, API credentials, or LangSmith setup. Follow the instructions in the relevant notebook. Never upload API keys or secret credentials to GitHub.

---

# 🎯 Key Concepts Learned

Through these assignments and projects, I gained practical exposure to:

### Natural Language Processing
- Text processing and tokenization
- POS tagging and chunking
- Token classification
- Transformer-based NLP
- Subword token alignment
- Sequence-labeling evaluation

### Generative AI
- Fundamentals of Generative AI
- Large Language Models
- Prompt Engineering
- Dynamic prompt templates
- Structured chat prompts
- Input validation and prompt guardrails

### LangChain and LLM Applications
- LangChain architecture
- LCEL pipelines
- Modular chain development
- Resume information extraction
- Candidate matching and scoring workflows

### LLM Observability
- LangSmith tracing
- Prompt debugging
- Token usage monitoring
- Latency tracking
- Testing different candidate scenarios

---

# 📈 Learning Outcomes

This internship work helped me strengthen my understanding of how AI applications are designed and implemented.

Key outcomes:

1. Understood the fundamentals of NLP and Generative AI.
2. Worked with Transformer-based models for token classification.
3. Learned to create reusable and dynamic prompts using LangChain.
4. Developed modular LLM processing workflows.
5. Explored AI-based resume screening and candidate evaluation.
6. Used LangSmith to trace and debug LLM applications.
7. Improved practical Python, documentation, and problem-solving skills.

---

# 📁 Repository Structure

```text
Innomatics_Research_labs_Internship_GenAI_Tasks/
│
├── Blog/
│
├── Final project/
│
├── Task1/
│
├── Task3/
│
└── README.md
```

*The project descriptions and notebook names above reflect the files documented in the repository README. Refer to the folders for the latest implementation files.*

---

# 👩‍💻 Author

**Bhuvaneshwari Rebba**

Data Science & AI Intern  
Innomatics Research Labs

### 🔗 Connect and Explore

- **GitHub:** [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)
- **Repository:** [Innomatics Research Labs – GenAI Tasks](https://github.com/Bhuvaneshwari244/Innomatics_Research_labs_Internship_GenAI_Tasks)

---

⭐ If you find this repository useful, feel free to explore the notebooks and follow my learning journey in Data Science, NLP, and Generative AI.

**Learning by building. Improving through experimentation. Growing with AI.**
