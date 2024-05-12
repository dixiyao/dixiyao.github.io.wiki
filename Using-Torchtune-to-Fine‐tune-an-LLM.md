# Using Torchtune to Fine-tune an LLM
First step, you need to install the `torchtune` and update the `torch` to the lastest version
```
pip install --upgrade torch torchvision torchtext
pip install torchtune
```
After that, to fine-tune a large language model, you need to download the pre-trained language model. Take Llama3 as an example
```
tune download meta-llama/Meta-Llama-3-8B --output-dir {dir_save_models} --hf-token={huggingface_token}
```
For Llama2 and Llama3, you need to go to the HuggingFace page (e.g. [Llama3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)) and get granted for the access. Then find your [token](https://huggingface.co/settings/tokens).

-------------------------------

After that, download the fine-tuning recipes from the [torchtune](https://github.com/pytorch/torchtune). The logic of torchtune cli is 
```
tune run {recipe_name} --config {config_file} {argument1}={...} {argument2}={...} ...
```
For example, if I want to fine-tune a Llama3 model on a single GPU with the QLoRA method, using supervised fine-tuning over dataset: grammar_dataset. I will use this command.
```
tune run lora_finetune_single_device --config recipes/configs/llama3/8B_qlora_single_device.yaml tokenizer.path=/data/dixi/original/tokenizer.model checkpointer.checkpoint_dir=/data/dixi/original checkpointer.dataset=torchtune.datasets.slimorca_dataset output_dir=Models/ output_dir=Outputs device=cuda
```
I set the tokenizer.path and checkpointer.checkpoint_dir to the directory where I downloaded my Llama3. I also set the dataset to a dataset I want to use and the device as a GPU. If you want to fine-tune on an Apple Silicon Chip, you can set `device=mps`.

The `torchtune` support loading dataset from huggingface. If the dataset is provided by the official dataset library in [`torchtune`](https://pytorch.org/torchtune/stable/api_ref_datasets.html), you can use it directly. Otherwise, you may need [further changes](#fine-tune-over-customized-dataset).

--------------------------------------

After the fine-tuning, you will see these two lines
```
INFO:torchtune.utils.logging:Model checkpoint of size 16.06 GB saved to Models/meta_model_0.pt
INFO:torchtune.utils.logging:Adapter checkpoint of size 0.04 GB saved to Models/adapter_0.pt
```
The first checkpoint is a model merging the original model and LoRA weights. The second checkpoint, which is much smaller is the LoRA weights.

-----------------------------------


You can quantize the model to speed up the generation with the command
```
tune run quantize --config quantization.yml
```
You need to customize the configuration file for quantization 
```
model:
 _component_: torchtune.models.llama3.llama3_8b

checkpointer:
 _component_: torchtune.utils.FullModelMetaCheckpointer
 checkpoint_dir: Models/
 checkpoint_files: [
 meta_model_0.pt,
 ]
 recipe_checkpoint: null
 output_dir: Models
 model_type: LLAMA3

device: cuda
dtype: bf16
seed: 1234

quantizer:
 _component_: torchtune.utils.quantization.Int4WeightOnlyQuantizer
 groupsize: 256
```
Here is an example of the [quantization.yml](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/fintune_llm/quantization_llama3_8b.yml)

You will get this output and the saved model 
```
INFO:torchtune.utils.logging:Model checkpoint of size 4.92 GB saved to Models/meta_model_0-4w.pt
```
---------------------------------
To evaluate the model, we can first simply generate some texts using the quantized model. 

Similarly, you need a configuration file for generation
```
model:
 _component_: torchtune.models.llama3.llama3_8b

checkpointer:
 _component_: torchtune.utils.FullModelTorchTuneCheckpointer
 checkpoint_dir: Models/
 checkpoint_files: [
 meta_model_0-4w.pt,
 ]
 output_dir: Models
 model_type: LLAMA3

device: cuda
dtype: bf16
seed: 1234

max_new_tokens: 300
top_k: 300
temperature: 0.6

tokenizer:
 _component_: torchtune.models.llama3.llama3_tokenizer
 path: /data/dixi/original/tokenizer.model

quantizer:
 _component_: torchtune.utils.quantization.Int4WeightOnlyQuantizer
 groupsize: 256
```

Here is an example of the [generation.yml](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/fintune_llm/generation_llama3_8b.yml)

And then you can have some fun

```
tune run generate --config generation.yml prompt="tell me a joke."
```

-------------------------------------

Apart from letting the fine-tuned LLM generate texts, we can have a more thorough evaluation with EleutherAI's evaluation harness. 

You need to first install a librarby
```
pip install lm_eval==0.4.*
```

Similarly, you need a configuration file
```
model:
 _component_: torchtune.models.llama3.llama3_8b

checkpointer:
 _component_: torchtune.utils.FullModelTorchTuneCheckpointer
 checkpoint_dir: Models/
 checkpoint_files: [
 meta_model_0-4w.pt,
 ]
 output_dir: Models
 model_type: LLAMA3

device: cuda
dtype: bf16
seed: 1234

# EleutherAI specific eval args
tasks: ["truthfulqa_mc2"]
limit: null
max_seq_length: 4096

tokenizer:
 _component_: torchtune.models.llama3.llama3_tokenizer
 path: /data/dixi/original/tokenizer.model

quantizer:
 _component_: torchtune.utils.quantization.Int4WeightOnlyQuantizer
 groupsize: 256
```

Here is an example of the [evaluation.yml](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/fintune_llm/evaluation_llama3_8b.yml)

and then you can use the command
```
tune run eleuther_eval --config evaluation.yaml
```

And then you can get the evaluation result
```
2024-05-10:01:43:59,970 INFO [eleuther_eval.py:196] Eval completed in 831.68 seconds.
2024-05-10:01:43:59,970 INFO [eleuther_eval.py:198] truthfulqa_mc2: {'acc,none': 0.3923806340741179, 'acc_stderr,none': 0.01384709044017937, 'alias': 'truthfulqa_mc2'}
```

Please refer to more details in the official document of [`torchtune`](https://pytorch.org/torchtune/stable/overview.html).

## Fine-Tune over Customized Dataset
### Fine-Tune over Hugging Face Dataset
It is better to config your dataset in the configuration file rather than providing arguments in the CLI though it is viable. In the `dataset:` section in your configuration file. 

In the first step, you need to understand what training task you are going to do. For example, if you are going to do supervised fine-tuning with text-generation data or instruction tuning, you need to use `torchtune.datasets.instruct_dataset`.


You configuration should look like this
```
dataset:
 _component_: torchtune.datasets.instruct_dataset
 source: {huggingface_source}
 template: CustomTemplate
 train_on_input: True
 max_seq_len: 512
```

For the `{huggingface_source}`, you just need to copy and paste the name of the dataset on HuggingFace. For `CustomTemplate`, you can either use a provided [template](https://pytorch.org/torchtune/stable/api_ref_data.html) or you customize your own templates.

### Fine-Tune over Fully Customized Dataset
Considering the use cases of fine-tuning an LLM with supervised fine-tuning (SFT), it is highly likely we are fine-tuning over a completely closed source dataset such as your own papers or conversations with your friends. You may want to have a fine-tuned LLM which can write papers or automatically respond to your friends. So, you need to use your own dataset.

I will use this [BWB dataset](https://github.com/EleanorJiang/BlonDe) as an example, where we can fine-tune to let the LLM generate some texts in the style of Chinese novels.

To have a customized dataset, you need two components and another optional one. First, you need a function for returning an instance of your Dataset. For example, I have a function `bwb_dataset` for returning my dataset class `BWBDataset`. In your dataset class, you need to define how you retrieve each data sample in the functions `__init__` and `__getitem__`. You also need to construct how messages are input into the LLM with a given data sample in function`_prepare_sample`.

After that, you can also use `Template` to better format your input prompt. This is optional.

Now, in the file `torchtune/dataset/__init__.py`, you need to add your customized dataset like this
```
from torchtune.datasets._chat import chat_dataset, ChatDataset
from torchtune.datasets._concat import ConcatDataset
from torchtune.datasets._grammar import grammar_dataset
from torchtune.datasets._instruct import instruct_dataset, InstructDataset
from torchtune.datasets._samsum import samsum_dataset
from torchtune.datasets._slimorca import slimorca_dataset
from torchtune.datasets._stack_exchanged_paired import stack_exchanged_paired_dataset

from torchtune.datasets.bwb import bwb_dataset

__all__ = [
 "alpaca_dataset",
 "alpaca_cleaned_dataset",
 "grammar_dataset",
 "samsum_dataset",
 "stack_exchanged_paired_dataset",
 "InstructDataset",
 "slimorca_dataset",
 "ChatDataset",
 "instruct_dataset",
 "chat_dataset",
 "ConcatDataset",
 "bwb_dataset",
]
```
And run following command in the root folder of package `torchtune`.
```
pip install .
```

After these, in your configuration file, place your function for returning dataset class as a module under `_component_` and write other arguments under `dataset:`.
```
dataset:
 _component_: torchtune.datasets.bwb_dataset
 source: data/BWB_dataset/train
```

And then you can use the customized dataset to do supervised fine-tuning.

Here is the [configuration file](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/fintune_llm/example_BWBdataset_llama3_8B_qlora_single_device.yaml) I used to fine-tune a Llama3-8b model with BWB dataset. And the [code](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/fintune_llm/bwb.py) for the Dataset class of BWB dataset.

Please refer to more details about dataset configuration in `torchtune` [here](https://pytorch.org/torchtune/stable/tutorials/datasets.html).


## Other Notice
- One thing which is not very friendly with the `torchtune` is that it does not provide proper interfaces for changing the cache directory for Hugging Face downloading models or datasets. For example, `cache_dir={your_dir}` in `load_dataset()` function. As a result, if you want to use another cache directory, you need to set such an environment variable:
```
export HF_DATASETS_CACHE={your_dir}
```

- For the current version of `torchtune`, it only supports loading only one checkpoint file. Hence, if you want to further process the model fine-tuned by LoRA, you need to use the model which has merged original weights and LoRA matrices.
