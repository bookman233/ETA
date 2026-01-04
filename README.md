## Improving Fast Adversarial Training Paradigm: An Example Taxonomy Perspective

## Datasets
- **Training and Evaluation data**:  
  - CIFAR10, CIFAR100, Tiny ImageNet, and ImageNet-100

## Training
Run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 python ETA.py
```

## Evaluations
Run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 python Eval_Results.py --arch '' --dataset '' --model_path '' --model_name '' --save_file_name ''
```

## Acknowledgements
The code refers to [PGK](https://github.com/jiaxiaojunQAQ/FGSM-PGK).  

We thank the authors for sharing sincerely.

## License
This project is released under the MIT License.
