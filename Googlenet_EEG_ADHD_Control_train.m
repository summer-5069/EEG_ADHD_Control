% 调用MATLAB中的Googlenet工具箱进行迁移学习
clc;close all;clear;
  Location = '/home/hoo/Desktop/Gnet_EEG_ADHD_Control_train';
%Location ='D:\Gnet_AD_CN_MCI_barplot';
% unzip('MerchData.zip');
% imds = imageDatastore('MerchData',...  
          imds = imageDatastore(Location,...               
                       'IncludeSubfolders',true,...
                       'LabelSource','foldernames');
[imdsTrain,imdsValidation]=splitEachLabel(imds,0.8,'randomized');
net = googlenet; 
lgraph = layerGraph(net);
inputSize = net.Layers(1).InputSize;

lgraph = removeLayers(lgraph,{'loss3-classifier','prob','output'});
numClasses = numel(categories(imdsTrain.Labels));
newLayers = [ fullyConnectedLayer(numClasses,'Name','fc','weightLearnRateFactor',10,'BiasLearnRateFactor',10)
              softmaxLayer('Name','softmax')
              classificationLayer('Name','classoutput')];
lgraph = addLayers(lgraph,newLayers);
lgraph = connectLayers(lgraph,'pool5-drop_7x7_s1','fc'

layers = lgraph.Layers;
connections = lgraph.Connections; 
lgraph = createLgraphUsingConnections(layers,connections);

pixelRange = [-30 30];
imageAugmenter = imageDataAugmenter(...
                                    'RandXReflection',true,...
                                    'RandXTranslation',pixelRange,...
                                    'RandYTranslation',pixelRange);
 augimdsTrain = augmentedImageDatastore(inputSize(1:2),imdsTrain, ...
     'DataAugmentation',imageAugmenter,'ColorPreprocessing','gray2rgb');

augimdsValidation = augmentedImageDatastore(inputSize(1:2),imdsValidation);
ExecutionEnvironment='multi-gpu'; 
%ExecutionEnvironment='parallel'; 
options = trainingOptions('sgdm', ...
    'MiniBatchSize',64, ...
    'MaxEpochs',1000, ...
    'InitialLearnRate',0.0005,....
    'ValidationData',augimdsValidation, ...
    'ValidationFrequency',50, ... 
    'ValidationPatience',Inf, ...
    'Verbose',true ,...
    'ExecutionEnvironment',ExecutionEnvironment,...
    'Plots','training-progress');
   
googlenetTrain = trainNetwork(augimdsTrain,lgraph,options);
 
[YPred,probs]=classify(googlenetTrain,augimdsValidation);
accuracy=mean(YPred==imdsValidation.Labels) 

save EEG_ADHD_Control_subjbar_allchannels_trained_model.mat  googlenetTrain;

