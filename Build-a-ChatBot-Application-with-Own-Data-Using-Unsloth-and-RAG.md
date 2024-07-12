# Build a ChatBot Application with Own Data Using Unsloth and RAG

In this tutorial, I would like to introduce how we can use our own chatting data to build a Chatbot starting from a pre-trained model. With a pre-trained model, we will first fine-tune the model, with specific techniques such as SFT, DPO, ORPO. We then apply the method of RAG. And I will introduce how we can deploy the final model as an application on the Hugging Face.

## Prepare the Data
So, the first step is to provide the data used for fine-tuning an LLM. Usually speaking, it is better to put them in the `.csv` format, with instruction, input and output. For the data of conversation, we can make it easier as the questions and answers. 

### Dataset for SFT
The easiest way is to do the supervised fine-tuning where we fine-tune an LLM model using Q&A data. To export the chat data, we have some existing tools. This is a [converter](https://github.com/gabekanegae/telegram-export-converter) which can transform the html or json data into the format of `.csv`. An example is Telegram. We also have [some tools](https://github.com/BlueMatthew/WechatExporter) to export WeChat data. With these existing tools and scripts, we are able to construct data csv dataset for fine-tuning LLM.


### Dataset for DPO and ORPO
If we are going to use fine-tuning methods like DPO or ORPO, we need to prepare a preferred answer and a rejected answer. With the available chat data, we can use the existing conversation as the preferred answer. 

Regarding the rejected answer, a simple way is to use the existing model such as `Llama3` to generate a reference answer and use it as the not-preferred answer. Here is an example of the [script](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/data_prepare/generate_selected_ds.py) where I used `llama-3-8b-Instruct-bnb-4bit` model to generate the answers and use them as the rejected answers.

## Fine-tuning Phase
Before we start the fine-tuning, we may need to choose a pre-trained model that depends on available resources like GPUs, memory and so on. Some popular options include `Llama3-8B`, `Mistral v0.3 (7B)`, `Gemma 2 (9B)`, `Phi-3 (mini)`, and `TinyLlama`. In this tutorial, we start with the `Llama3-Instruct (8B)` with 4-bit quantization widths.

### SFT
For supervised fine-tuning, we will use [Unsloth](https://github.com/unslothai/unsloth), which is easy to use and can save a lot of memory space. The one issue is that *Unsloth can only work on Nvidia GPUs*. As a result, we need to have CUDA installed. The details of the install of Unsloth are in its official repo and documents.

In the first step, we import necessary packages and set up the loggings
```
import sys
import argparse
import logging

import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported,FastLanguageModel

logger = logging.getLogger()
logger.setLevel(logging.CRITICAL)
file_handler = logging.FileHandler('unsloth_qa_finetuning.log')
logger.addHandler(file_handler)
```

The next thing we need to do is doing some initialization. 

We first need the model and tokenizer
```
    if model_name == "mistral-7b":
            self.model_name = "unsloth/mistral-7b-v0.3"
        else:
            self.model_name = "unsloth/llama-3-8b-Instruct-bnb-4bit"
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name = self.model_name,
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
            #token = "hf_xxx", # use one if using gated models like meta-llama/Llama-2-7b-hf
        )
```
And then we will use the LoRA method to fine-tune the model weights.
```
    self.model = FastLanguageModel.get_peft_model(
           self.model,
            r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj",],
            lora_alpha = 16,
            lora_dropout = 0, # Supports any, but = 0 is optimized
            bias = "none",    # Supports any, but = "none" is optimized
            # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
            use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
            random_state = 1112,
            use_rslora = False,  # We support rank stabilized LoRA
            loftq_config = None, # And LoftQ
        )
```
And we need a prompt template for the conversation.

With all these set, we need to load the data
```
    def load_data(self):
        """
        Load the train and test dataset.
        """
        EOS_TOKEN = self.tokenizer.eos_token # Must add EOS_TOKEN
        def formatting_prompts_func(examples):
            inputs       = examples["Student Question"]
            outputs      = examples["Professor Response"]
            texts = []
            for input, output in zip(inputs, outputs):
                # Must add EOS_TOKEN, otherwise your generation will go on forever!
                text = self.prompt_template.format(input, output) + EOS_TOKEN
                texts.append(text)
            return { "text" : texts, }
        
        dataset = Dataset.from_csv(<your-file-path>, encoding="utf-8", lineterminator='\n', delimiter=";")
        self.train_dataset=dataset.map(formatting_prompts_func,batched=True)
```

If we are using a csv formatted data, this step will be very easy with little modifications. And we will be able to do the training. In the training arguments, there are several parameters to set. One important hyper-parameter is the max step. It may vary case by case.
```
    trainer = SFTTrainer(
            model = self.model,
            tokenizer = self.tokenizer,
            train_dataset = self.train_dataset,
            dataset_text_field = "text",
            max_seq_length = self.max_seq_length,
            dataset_num_proc = 2,
            packing = False, # Can make training 5x faster for short sequences.
            args = TrainingArguments(
                per_device_train_batch_size = 2,
                gradient_accumulation_steps = 4,
                warmup_steps = 5,
                max_steps = 1000,
                learning_rate = 2e-4,
                fp16 = not is_bfloat16_supported(),
                bf16 = is_bfloat16_supported(),
                logging_steps = 1,
                optim = "adamw_8bit",
                weight_decay = 0.01,
                lr_scheduler_type = "linear",
                seed = 1112,
                output_dir = "outputs",
                report_to="tensorboard",
            ),
        )
```
And then we can do the evaluation:
```
def evalute(self):
        FastLanguageModel.for_inference(self.model)
        inputs = self.tokenizer(
        [    
            self.prompt_template.format(
                <your-prompt>, 
                ""
            )
        ], return_tensors = "pt").to("cuda")

        from transformers import TextStreamer
        text_streamer = TextStreamer(self.tokenizer)
        _ = self.model.generate(**inputs, streamer = text_streamer, max_new_tokens = 128)
```
And save the model:
```
self.model.save_pretrained(output_dir)
self.tokenizer.save_pretrained(output_dir)
```

The complete script for doing the SFT is in this [link](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/finetune/sft.py). 

### DPO and ORPO
Another fine-tuning solution is to use the DPO. The complete process is quite similar to the process of SFT if we use Unsloth. The only difference is that we will use the DPO trainer or ORPO trainer to do this:
```
dpo_trainer = DPOTrainer(
    model = model,
    ref_model = None,
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 8,
        warmup_ratio = 0.1,
        num_train_epochs = 3,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        seed = 42,
        output_dir = "outputs",
    ),
    beta = 0.1,
    train_dataset = dataset,
    # eval_dataset = YOUR_DATASET_HERE,
    tokenizer = tokenizer,
    max_length = 2049,
    max_prompt_length = 512,
)
dpo_trainer.train()
```
An important hyper-parameter is `num_train_epoch` where `3` should be enough. The complete script is in this [link](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/finetune/dpo.py).

You can check my fine-tuned model on my [Hugging Face](https://huggingface.co/dixiyao/professor-bot-dpo_3epochs).

## RAG
RAG is a type of methods where we do no change the model weights. *RAG is an AI framework for retrieving facts from an external knowledge base to ground large language models (LLMs) on the most accurate, up-to-date information and to give users insight into LLMs' generative process.*. So, to do this, we can revise the previous dataset to keep some data which are especially important for the LLM to use.

Before, we start the RAG. We first need to upload our model to the Hugging Face.  So, when we use the Hugging Face space, we can directly use the Hugging Face API to load the model rather than Unsloth, which increase the compatibility. Here is the [script](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/hugging_face/upload_huggingface.py) for uploading model. *Note, you need to prepare a write token for this*. 

We will use the `langchain` to do the task of document retrieval. You can find the complete [script](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/hugging_face/rag.py) of RAG here.

## Deploy the Application
With all these set, we are going to deploy the model on the Hugging Face. We need to start a Hugging Face and select the corresponding computing unit. I would recommend `ZeroGPUA100` which is free for Hugging Face Pro users. To use this type of resource, we need to enable the `Dev mode`. You can explore more about `ZeroGPU` [here](https://huggingface.co/zero-gpu-explorers). The documents about HuggingFace space are [here](https://huggingface.co/docs/hub/en/spaces-overview).

### Requirements and Set up
To enable the `ZeroGPUA100`, in our scripts of using LLM to generate text, we need to add `@spaces.GPU` before the function. For example
```
    @spaces.GPU
    def generate(self, query, retrieved_context):
        ...
```

We also need to prepare a `requirements.txt` to include the necessary packages.

Apart from these, we need to set some secret in the space. In the settings, we need to put all needed environment variables and secrets here.
![](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/pictures/variables.png)

For example, we need to put the secrets like tokens and passwords here.

### Interface
There are different options for the interface. Here I choose the interface with Gradio. The code of the interface is at [`app.py`](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/hugging_face/app.py). As my application is still under testing, I put the password and username here.
![](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/pictures/app.png)
The internal interface is like this:
![](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/pictures/chatbot.png)
And we can start the chatting.

The complete code for this app is in my [Hugging Face space](https://huggingface.co/spaces/dixiyao/chatbot-professor).

### Last Step!

In the last step, embed this space and share to others!
![](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/pictures/embed.png)

Here is my application:
**[LINK](https://dixiyao-chatbot-professor.hf.space)**!!
