# Build a ChatBot Application with Own Data Using Unsloth and RAG

In this tutorial, I would like to introduce how we can use our own chatting data to build a Chatbot starting from a pre-trained model. With a pre-trained model, we will first fine-tune the model, with specific techniques such as SFT, DPO, ORPO. We then apply the method of RAG. And I will introduce how we can deploy the final model as an application on the Hugging Face.

## Prepare the Data
So, the first step is to provide for the data used for fine-tuning an LLM. Usually speaking, it is better to put them in the `.csv` format, with instruction, input and output. For the data of conversation, we can make it easier as the questions and answers. 

### Dataset for DPO and ORPO
If we are going to use the fine-tuning methods like DPO or ORPO, we need to prepare a preferred answer and a rejected answer. With the available chat data, we can use the existing conversation as the preferred answer. 

Regarding the rejected answer, a simple way is to use the existing model such as `Llama3` to generate a reference answer and use it as the not-preferred answer. Here is an example of the [script](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/tutorials/chatbot/data_prepare/generate_selected_ds.py) where I used `llama-3-8b-Instruct-bnb-4bit` model to generate the answers and use them as the rejected answers.