# Synthesis Examples

This directory contains example configurations for different data synthesis use cases using the `oumi synth` command. Each example demonstrates how to generate specific types of synthetic training data.

## Available Examples

1. [Question-Answer Generation](#1-question-answer-generation-question_answer_synthyaml) - Generate QA pairs with varying difficulty
2. [Data Augmentation](#2-data-augmentation-data_augmentation_synthyaml) - Create variations of existing datasets
3. [Instruction Following](#3-instruction-following-instruction_following_synthyaml) - Generate diverse task instructions
4. [Multi-turn Conversations](#4-multi-turn-conversations-conversation_synthyaml) - Create dialogue datasets
5. [Domain-specific QA](#5-domain-specific-qa-domain_qa_synthyaml) - Generate domain-focused training data
6. [Dynamic Few-Shot Sampling](#6-dynamic-few-shot-sampling-dynamic_few_shot_synthyaml) - Randomly sample examples for diversity
7. [Multi-turn Conversation Synthesis](#7-multi-turn-conversation-synthesis-multiturn_conversation_synthyaml) - Generate dynamic, variable-length conversations
8. [Library Tool-Use Synthesis](#8-library-tool-use-synthesis-library_tool_use_synthyaml) - Generate tool-using assistant conversations against a lookup environment
9. [Web Search Tool-Use Synthesis](#9-web-search-tool-use-synthesis-web_search_synthyaml) - Generate tool-using assistant conversations backed by a live HTTP search endpoint

### 1. Question-Answer Generation (`question_answer_synth.yaml`)

**Purpose**: Generate QA pairs from documents or contexts for training conversational models.

**What it does**: Creates geography quiz questions with varying difficulty levels (easy, medium, hard) across different topics (capitals, physical geography, countries, climate).

**Key features**:
- Uses example questions for few-shot learning
- Generates both questions and answers separately
- Includes difficulty and topic classification
- Produces 50 samples with balanced difficulty distribution

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/question_answer_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "difficulty": "easy",
  "topic": "climate",
  "cleaned_question": "Which climate has hot temperatures year-round and high levels of rainfall?",
  "cleaned_answer": "The climate zone characterized by hot temperatures year-round and high levels of rainfall, typically found near the Earth's equator, is the tropical rainforest climate, also known as the equatorial climate or tropical wet climate.",
  "conversation": {
    "conversation_id": "conversation-f6ffd3b5-2605-420a-be16-704772a17de8",
    "messages": [
      {
        "content": "Which climate has hot temperatures year-round and high levels of rainfall?",
        "role": "user"
      },
      {
        "content": "The climate zone characterized by hot temperatures year-round and high levels of rainfall, typically found near the Earth's equator, is the tropical rainforest climate, also known as the equatorial climate or tropical wet climate.",
        "role": "assistant"
      }
    ],
    "metadata": {}
  }
}
```

</details>

### 2. Data Augmentation (`data_augmentation_synth.yaml`)

**Purpose**: Create variations of existing datasets by sampling different attributes and regenerating content.

**What it does**: Takes existing instruction-response pairs and creates variations with different styles (professional, casual, educational) and complexity levels (simple, detailed, expert).

**Key features**:
- Uses input data from existing datasets
- Generates augmented versions with different styles and complexity
- Preserves original data for comparison
- Demonstrates combination sampling for specific style-complexity pairs

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/data_augmentation_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "original_instruction": "What's the weather like in Seattle today?",
  "original_input": "",
  "original_response": "I apologize, but I don't have access to real-time weather information for Seattle.",
  "augmentation_type": "rephrase",
  "phrasing_style": "formal",
  "specificity_level": "precise",
  "cleaned_instruction": "Please provide a comprehensive report on the current meteorological conditions in Seattle, Washington. I require specific details on temperature, precipitation, wind speed, and cloud cover for today's date. Kindly ensure the information is up-to-date and accurate as of the most recent weather update for the city.",
  "cleaned_response": "I apologize, but I don't have access to real-time or up-to-date meteorological data for Seattle, Washington. As an AI language model, I'm not able to provide current information on temperature, precipitation, wind speed, or cloud cover for today's date in Seattle. For the most accurate and recent weather conditions, I recommend checking a reliable weather service or meteorological website.",
  "conversation": {
    "conversation_id": "conversation-485db404-87ea-47c1-8b3e-60cc771da4fc",
    "messages": [
      {
        "content": "Please provide a comprehensive report on the current meteorological conditions in Seattle, Washington. I require specific details on temperature, precipitation, wind speed, and cloud cover for today's date. Kindly ensure the information is up-to-date and accurate as of the most recent weather update for the city.",
        "role": "user"},
      {
        "content": "I apologize, but I don't have access to real-time or up-to-date meteorological data for Seattle, Washington. As an AI language model, I'm not able to provide current information on temperature, precipitation, wind speed, or cloud cover for today's date in Seattle. For the most accurate and recent weather conditions, I recommend checking a reliable weather service or meteorological website.",
        "role": "assistant"}
    ],
    "metadata": {}
  }
}
```

</details>

### 3. Instruction Following (`instruction_following_synth.yaml`)

**Purpose**: Generate instruction-response pairs with varying complexity and domains.

**What it does**: Creates diverse task instructions across multiple domains (writing, analysis, coding, math, science, business) with different complexity levels and task formats.

**Key features**:
- Multi-domain instruction generation
- Varying complexity levels (beginner, intermediate, advanced)
- Different task formats (explain, create, analyze, solve, summarize)
- Balanced distribution with targeted combinations

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/instruction_following_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "domain": "writing",
  "complexity": "beginner",
  "task_format": "create",
  "cleaned_instruction": "Write a short story of 250-300 words about a child's first day of school. Include descriptions of the child's emotions, the classroom environment, and an interaction with a new classmate.",
  "cleaned_response": "Lily's heart raced as she clutched her mother's hand...already looking forward to tomorrow's adventures.",
  "conversation": {
    "conversation_id": "conversation-0670db9d-6147-4d71-bcbd-a05a7f8f8d1a",
    "messages": [
      {
        "content": "Write a short story of 250-300 words about a child's first day of school. Include descriptions of the child's emotions, the classroom environment, and an interaction with a new classmate.",
        "role": "user"
      },
      {
        "content": "Lily's heart raced as she clutched her mother's hand...already looking forward to tomorrow's adventures.",
        "role": "assistant"
      }
    ],
    "metadata": {}
  }
}
```

</details>

### 4. Conversation Agent (`conversation_synth.yaml`)

**Purpose**: Create multi-turn conversations by chaining generated responses. Includes examples of structured actions parseable for tool-use.

**What it does**: Generates realistic customer support conversations with different scenarios, customer personalities, and resolution outcomes.

**Key features**:
- Multi-turn conversation generation (4 messages)
- Different customer personalities (friendly, frustrated, confused, demanding, curious)
- Various support scenarios (account issues, billing, product questions, technical support, refunds)
- Converts to chat format for training
- Demonstrates conversation flow and natural progression

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/conversation_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "scenario": "account_issue",
  "customer_type": "concise",
  "customer_interaction": "cooperative",
  "cleaned_opener": "Can't log in. Need password reset ASAP. BrightTech account.",
  "cleaned_agent_response": "<ACTION>\ntype: CLARIFY\nparameters: { \"reason\": \"Need email address to proceed with escalation\" }\n</ACTION>\nI apologize for the inconvenience you're experiencing with logging into your BrightTech account. To assist you with a password reset, I'll need to escalate this to our account specialists. Could you please provide the email address associated with your BrightTech account?",
  "cleaned_followup": "jsmith@email.com. That's the one.",
  "cleaned_final_response": "<ACTION>\ntype: ESCALATE\nparameters: { \"account_email\": \"jsmith@email.com\", \"reason\": \"Password reset request\" }\n</ACTION>\nThank you for providing your email address. I've escalated your password reset request to our account specialists. They will process your request as soon as possible and send instructions to jsmith@email.com on how to reset your password. Please check your email inbox (including spam/junk folders) for further instructions. Is there anything else I can help you with regarding your BrightTech account?",
  "conversation": {
    "conversation_id": "conversation-8658569a-8024-48e5-831e-00f0fbe150a6",
    "messages": [
      {
        "content": "You are CareBot...",
        "role": "system"
      },
      {
        "content": "Can't log in. Need password reset ASAP. BrightTech account.",
        "role": "user"
      },
      {
        "content": "<ACTION>\ntype: CLARIFY\nparameters: { \"reason\": \"Need email address to proceed with escalation\" }\n</ACTION>\nI apologize for the inconvenience you're experiencing with logging into your BrightTech account. To assist you with a password reset, I'll need to escalate this to our account specialists. Could you please provide the email address associated with your BrightTech account?",
        "role": "assistant"
      },
      {
        "content": "jsmith@email.com. That's the one.",
        "role": "user"
      },
      {
        "content": "<ACTION>\ntype: ESCALATE\nparameters: { \"account_email\": \"jsmith@email.com\", \"reason\": \"Password reset request\" }\n</ACTION>\nThank you for providing your email address. I've escalated your password reset request to our account specialists. They will process your request as soon as possible and send instructions to jsmith@email.com on how to reset your password. Please check your email inbox (including spam/junk folders) for further instructions. Is there anything else I can help you with regarding your BrightTech account?",
        "role": "assistant"
      }
    ],
    "metadata": {}
  }
}
```

</details>

### 5. Domain-specific QA (`domain_qa_synth.yaml`)

**Purpose**: Generate domain-specific training data by conditioning on domain attributes.

**What it does**: Creates medical Q&A data across different medical specialties with appropriate context and complexity levels.

**Key features**:
- Medical specialty focus (cardiology, dermatology, pediatrics, neurology, orthopedics, endocrinology)
- Context-aware generation (patient education, diagnosis support, treatment guidance, prevention advice)
- Complexity levels for different audiences (basic, intermediate, professional)
- Includes medical terminology explanations
- Demonstrates domain-specific content generation

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/domain_qa_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "specialty": "dermatology",
  "context_type": "prevention_advice",
  "complexity_level": "basic",
  "cleaned_question": "What are three important steps you can take to protect your skin from sun damage and reduce your risk of skin cancer?",
  "cleaned_answer": "Here are three important steps you can take to protect your skin from sun damage...",
  "conversation": {
    "conversation_id": "conversation-ea1eccda-d7ba-4b34-86f9-52989aa11ae6",
    "messages": [
      {
        "content": "What are three important steps you can take to protect your skin from sun damage and reduce your risk of skin cancer?",
        "role": "user"
      },
      {
        "content": "Here are three important steps you can take to protect your skin from sun damage...",
        "role": "assistant"
      }
    ],
    "metadata": {}
  }
}
```

</details>

### 6. Dynamic Few-Shot Sampling (`dynamic_few_shot_synth.yaml`)

**Purpose**: Demonstrate the dynamic few-shot sampling feature for creating diverse training tasks with randomly selected examples.

**What it does**: Randomly samples N examples from a pool for each synthesis sample, enabling dynamic few-shot learning patterns. Each synthesis sample gets a different combination of examples, increasing diversity.

**Key features**:
- **Dynamic sampling**: Randomly selects 3 examples per synthesis sample from a pool of 6
- **Bracket notation**: Reference sampled items using `{source_id[0].field}` syntax
- **Multiple source types**: Works with `input_examples`, `input_data`, and `input_documents`
- **Backwards compatible**: Default round-robin mode still works when `num_shots` is not specified

**How it works**:
```yaml
input_examples:
  - id: few_shot_examples
    num_shots: 3        # Randomly sample 3 examples per synthesis sample
    examples:
      - task_type: "summarization"
        example_input: "..."
        example_output: "..."
      # ... more examples ...

generated_attributes:
  - id: instruction
    instruction_messages:
      - role: USER
        content: |
          Example 1:
          Task Type: {few_shot_examples[0].task_type}
          Input: {few_shot_examples[0].example_input}

          Example 2:
          Task Type: {few_shot_examples[1].task_type}
          Input: {few_shot_examples[1].example_input}
```

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/dynamic_few_shot_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```
{
  "conversation": {
    "conversation_id": "conversation-a23bad45-6d12-4c1a-9864-80eeda592ce3",
    "messages": [
      {
        "content": "Task Type: extraction\nInput: Dr. Sarah Chen will be presenting her research on quantum computing at the International Technology Conference on March 15th, 2024, at 2:30 PM in Room 405 of the Convention Center. Registration costs $150 per person.",
        "role": "user"
      },
      {
        "content": "Here are the extracted details from the text:\n\n**Event Information:**\n- **Presenter:** Dr. Sarah Chen\n- **Topic:** Research on quantum computing\n- **Event Name:** International Technology Conference\n- **Date:** March 15th, 2024\n- **Time:** 2:30 PM\n- **Location:** Room 405, Convention Center\n- **Registration Cost:** $150 per person",
        "role": "assistant"
      }
    ],
    "metadata": {}
  },
  "few_shot_examples[0].task_type": "sentiment_analysis",
  "few_shot_examples[0].example_input": "This movie was absolutely fantastic! I loved every minute of it.",
  "few_shot_examples[1].task_type": "extraction",
  "few_shot_examples[1].example_input": "John Smith lives at 123 Main St, New York, NY 10001.",
  "few_shot_examples[2].task_type": "rewriting",
  "few_shot_examples[2].example_input": "The cat sat on the mat."
}
```
</details>

### 7. Multi-turn Conversation Synthesis (`multiturn_conversation_synth.yaml`)

**Purpose**: Generate dynamic, variable-length multi-turn conversations using `multiturn_attributes` with conversation planning and role-based turn generation.

**What it does**: Creates realistic customer support conversations where the system first plans the conversation flow, then generates each turn sequentially with full conversation context. Unlike the chained approach in `conversation_synth.yaml`, this produces variable-length conversations (2-6 rounds, i.e. 4-12 messages) with natural back-and-forth dialogue.

**Key features**:
- **Multi-turn conversation generation** with variable length (2-6 rounds / 4-12 messages per conversation)
- **Conversation planning**: The system automatically generates a turn-by-turn plan before generating the conversation
- **Role-based instructions**: Separate instruction templates for USER and ASSISTANT roles
- **Generated context attributes**: Customer name, issue details, and opening message are generated before the conversation begins
- **Multiple sampled dimensions**: Support scenarios, customer personalities (concise, friendly, frustrated, confused, demanding, curious, skeptical), and interaction styles (cooperative, escalated, incomplete, difficult)
- **Weighted sampling**: Custom `sample_rate` values control the distribution of customer types and interaction styles
- **System prompt injection**: `output_system_prompt` prepends a system message to the final conversation output
- **Plan passthrough**: Both the conversation and its plan are included in the output via `passthrough_attributes`

**How it differs from `conversation_synth.yaml`**:

| Feature | `conversation_synth.yaml` | `multiturn_conversation_synth.yaml` |
|---|---|---|
| Approach | Chained `generated_attributes` | `multiturn_attributes` |
| Turn count | Fixed (4 messages) | Variable (2-6 rounds / 4-12 messages) |
| Context threading | Manual via attribute references | Automatic conversation history |
| Conversation planning | None | Automatic turn-by-turn plan |
| Output format | `transformed_attributes` (CHAT) | Native conversation object |

**How it works**:
```yaml
multiturn_attributes:
  - id: "support_conversation"
    min_turns: 2
    max_turns: 6

    role_instruction_messages:
      USER: |
        You are {customer_name}, a {customer_type.name} customer...
        Your specific issue: {issue_detail}
      ASSISTANT: |
        {system_instruction.description}
        Follow the plan's direction for this turn.

    output_system_prompt: |
      {system_instruction.description}

passthrough_attributes:
  - support_conversation
  - support_conversation_plan
```

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/multiturn_conversation_synth.yaml
```

<details>
<summary><strong>Example Output</strong></summary>

```json
{
  "support_conversation": {
    "conversation_id": "conversation-a1b2c3d4-5678-90ab-cdef-1234567890ab",
    "messages": [
      {
        "content": "You are CareBot, a customer service assistant for BrightTech Electronics...",
        "role": "system"
      },
      {
        "content": "Hey, my order BT-78234 says delivered but I never got it. What's going on?",
        "role": "user"
      },
      {
        "content": "<ACTION>\ntype: LOOKUP_ORDER\nparameters: { \"order_id\": \"BT-78234\" }\n</ACTION>\nI'm sorry to hear that. Let me look up order BT-78234 for you right away.",
        "role": "assistant"
      },
      {
        "content": "Yeah, it's been 3 days since it supposedly arrived.",
        "role": "user"
      },
      {
        "content": "<ACTION>\ntype: CLARIFY\nparameters: { \"reason\": \"Need to verify delivery details before escalating\" }\n</ACTION>\nI understand your frustration. Could you confirm the shipping address on the order so I can investigate further?",
        "role": "assistant"
      },
      {
        "content": "123 Main St, Apt 4B.",
        "role": "user"
      },
      {
        "content": "<ACTION>\ntype: ESCALATE\nparameters: { \"account_email\": \"customer@example.com\", \"reason\": \"Package marked delivered but not received at 123 Main St Apt 4B\" }\n</ACTION>\nThank you for confirming. I've escalated this to our shipping team for investigation. You should hear back within 24 hours.",
        "role": "assistant"
      }
    ],
    "metadata": {}
  },
  "support_conversation_plan": "Turn 1 (User): Customer reports missing package with order ID.\nTurn 2 (Assistant): Look up the order and acknowledge the issue.\nTurn 3 (User): Provide additional context about the delivery timeline.\nTurn 4 (Assistant): Ask for address verification.\nTurn 5 (User): Confirm the shipping address.\nTurn 6 (Assistant): Escalate to shipping team for investigation."
}
```

</details>

### 8. Library Tool-Use Synthesis (`library_tool_use_synth.yaml`)

**Purpose**: Generate multi-turn conversations where an assistant uses real tool calls against a lookup environment, exercising the full `EnvironmentConfig` + native tool-calling stack.

**What it does**: A library patron (one of three personas) chats with LibBot, an assistant that uses two tools — `list_book_catalog` and `lookup_book_status` — to answer questions and check borrow status. Tool calls are dispatched against a `lookup` environment that serves them from a small lookup table, so the same call returns the same result every time.

**Key features**:
- **Native tool calling**: assistant turns produce real `tool_calls` and the environment returns `Role.TOOL` messages — no text-format `<tool_call>` parsing.
- **Lookup environment**: tool outputs come from `env_kwargs.lookup_table`, not a model call. Same inputs → same outputs across runs.
- **Three patron personas**: `anxious_parent`, `enthusiastic_reader`, `busy_professional` — sampled per conversation.
- **Persona-aware planner**: the conversation planner receives the persona description and matches plan length/style accordingly (terse personas get tighter plans).
- **Catalog-grounded assistant prompt**: the assistant is explicitly forbidden from calling `lookup_book_status` with a `book_id` it hasn't seen in a recent `list_book_catalog` response — preventing fabricated lookups when patrons ask for off-catalog titles.
- **Multi-turn dialog**: 4-6 rounds (8-12 messages) per conversation, with up to 6 tool-call rounds within each assistant turn.

**How it differs from `multiturn_conversation_synth.yaml`**:

| Feature | `multiturn_conversation_synth.yaml` | `library_tool_use_synth.yaml` |
|---|---|---|
| Action format | Text-format `<ACTION>` blocks | Native `tool_calls` + `Role.TOOL` |
| State | Stateless prompt-only | Lookup env with lookup table |
| Reproducibility | Model-dependent | Lookup outputs are reproducible |

**Run with**:
```bash
oumi synth -c configs/examples/synthesis/library_tool_use_synth.yaml
```

### 9. Web Search Tool-Use Synthesis (`web_search_synth.yaml`)

**Purpose**: Generate multi-turn research conversations where an assistant calls a live HTTP JSON API via `EndpointEnvironment`.

**What it does**: Samples a research topic and question style, then runs a multi-turn conversation in which the assistant calls `web_search` against the Parallel Search v1 endpoint (`https://api.parallel.ai/v1/search`) and grounds its answers in the returned excerpts and URLs.

**Key features**:
- **Live HTTP `endpoint` environment**: forwards validated tool arguments directly to `https://api.parallel.ai/v1/search` using `request_format: arguments`.
- **Environment-based auth headers**: resolves `x-api-key` from `PARALLEL_API_KEY` via `headers_from_env` so no credentials are stored in YAML.
- **Safe retry default**: omits `max_retries`, inheriting the `arguments`-mode default of `0` to avoid repeating billed requests.
- **Provider-adaptable**: includes notes on updating `endpoint_url`, `headers_from_env`, and tool schemas to target other search or JSON API providers.

**Run with**:
```bash
export OPENAI_API_KEY="your-openai-api-key"
export PARALLEL_API_KEY="your-parallel-api-key"
oumi synth -c configs/examples/synthesis/web_search_synth.yaml
```

## Usage Tips

### Before Running

1. **Set up API access**: Most examples use Claude 3.5 Sonnet. Make sure you have:
   - Anthropic API key set in your environment (`ANTHROPIC_API_KEY`)
   - Or modify the `inference_config` to use a different model/engine

2. **Check output paths**: Examples save to files like `geography_qa_dataset.jsonl`. Modify `output_path` if needed.

3. **Adjust sample counts**: Start with smaller `num_samples` for testing, then scale up.

### Customization

- **Change the model**: Modify `inference_config.model.model_name` and `engine`
- **Adjust generation parameters**: Modify `temperature`, `max_new_tokens`, etc.
- **Add your own data**: Replace `input_examples` or add `input_data` paths
- **Modify attributes**: Change `sampled_attributes` and `generated_attributes` for your use case
- **Control distribution**: Use `sample_rate` and `combination_sampling` to control output distribution

### Common Modifications

```yaml
# Use a different model
inference_config:
  model:
    model_name: gpt-4o
  engine: OPENAI

# Add your own input data
strategy_params:
  input_data:
    - path: "path/to/your/data.jsonl"
      attribute_map:
        old_field: new_attribute

# Enable dynamic few-shot sampling
strategy_params:
  input_examples:
    - id: my_examples
      num_shots: 3      # Sample 3 random examples per synthesis sample
      examples:
        - field1: value1
          field2: value2
        # ... more examples ...

# Reference dynamic examples in templates
generated_attributes:
  - id: my_attribute
    instruction_messages:
      - role: USER
        content: |
          Example 1: {my_examples[0].field1}
          Example 2: {my_examples[1].field1}

# Generate more samples
num_samples: 100

# Use different output format
output_path: my_custom_dataset.jsonl

# Increase workers for higher throughput
inference_config:
  max_workers: 100  # Increase for higher generation throughput based on your API limts
```

## Next Steps

After generating synthetic data:

1. **Review the output**: Check the generated samples for quality and relevance
2. **Use for training**: Include the dataset in your training configuration (see our [training guide](../../../docs/user_guides/train/train.md) for more details)
3. **Iterate and improve**: Modify the synthesis config based on results
4. **Combine datasets**: Use multiple synthesis runs to create larger, more diverse datasets

For more information, see the [Data Synthesis Guide](../../../docs/user_guides/synth.md).
