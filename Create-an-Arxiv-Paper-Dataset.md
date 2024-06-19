# Create a dataset composed of Arxiv paper.

In this tutorial, we will have a look at how we can quickly get a dataset composed of the latest Arxiv papers.

It is a common case that we want to fine-tune an LLM with a dataset which has never been used for pre-training or seen by the LLM before. A typical solution is that we can use the latest Arxiv papers uploaded which definitely has not seen by LLM before its cut-off-date. We can easily consult the LLM itself about what is date range of its pre-training dataset is. We may also want to study some other questions such as what is the ability of an LLM on writing academic papers. In such a case, we may also want to use the Arxiv paper dataset.

## Download and Generate

In the first step, we are going to automatically download the Arxiv papers to the local. As the papers are archived organizationally, we can directly change the http address in the format of `https://arxiv.org/pdf/yymm.xxxxx.pdf`. `yy` represents year where we can use `24` and `mm` represents month where we can use `06`. `xxxxx` is a five-digit number starting from `00000`.  And then the dataset will be captured in the corresponding csv file where each row is the plain text of a paragraph. The script to download and generate dataset is [here](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/arxiv_dataset/download_and_generate.py)

## Clean the Dataset
After we download the plain text, we need to clean the dataset a little bit such as removing some unrecognized characters or some useless short sentences, links, etc. Here is an [example](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/arxiv_dataset/clean_dataset.py) showing how we can filter the dataset. You can also define your own rules to clean the dataset

## Further Process
After that, you can also use other tools to process the dataset. For example, you can use [augmentoolkit](https://github.com/e-p-armstrong/augmentoolkit) to put the plain text dataset in the form of Q&A.

## Example
Here is a [dataset](https://github.com/dixiyao/dixiyao.github.io/blob/master/website_resources/arxiv_dataset/arxiv_24_06_cleaned.csv) composed of first 225 papers uploaded in the June of 2024. 