
1. distribution of the data - it's adequate for test
2. more advanced model
3. paper completion- AI part


claims - 

a. we collected an adequate dataset (all.xlsx), although it's small, but it covers most conditions (we need to statistically analyze it and verify that it's comprehensive enough)

b. we train and test multiple AI models using data in all.xlsx and we use traditional filling ways as we normally used in AI (like KNN, fill with 0, etc.) to deal with the missing values here, and with the expert knowledge injected (as shown in the uploaded graph, if you can't understand it please let me know), we convert these knowledge into constraints during training; 

c. and then we propose a mixture of expert method to deal with the missing values - it's not reasonable to use traditional filling ways in chemestry because (help me find a reason, or leave a palceholder), so we split the data into 4 sub datasets (sub1-sub4.xlsx), and train models on each dataset, then we find a elegant mixture of expert algorithm inspired by the MoE in LLMs (help me figure this part out)

d. we'll then verify our model in real lab with limitations to see if it can really work in real world 

e(optional). Some scientific findings in the graphs like importance of factors, correlations, etc.

for correlations, we'll report the correlations of different models' setting and also the initial correlation matrix (save them), and also using the heatmap 

(maybe better models can have better correlation map - better means better alignment with the expert knowlege)


1. paper storyline - done
2. data analysis - done
3. complete the model part for claim b
4/ complete the MoE design and training code
5. paper completion




TODO:
1. liquid > 100?
