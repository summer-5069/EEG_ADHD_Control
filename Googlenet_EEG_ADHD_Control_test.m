clc;
close all;
clear;
set(0, 'DefaultAxesFontName', 'Times New Roman');
set(0, 'DefaultAxesFontSize', 16, 'DefaultAxesFontWeight', 'bold');
set(0, 'DefaultTextFontName', 'Times New Roman');
set(0, 'DefaultTextFontSize', 16);
load('/home/hoo/Desktop//Gnet_ADHD_Control_traindata/EEG_ADHD_Control_subjbar_allchannels_trained_model.mat');
Location = '/home/hoo/Desktop/Gnet_ADHD_Control_testdata';
imds = imageDatastore(Location,'includeSubfolders',true,'LabelSource','foldernames');
inputSize = googlenetTrain.Layers(1).InputSize; 
imdstest = augmentedImageDatastore(inputSize(1:2),imds);
tic;
YPred = classify(googlenetTrain,imdstest);
Prelabel=cellstr(YPred);
[pm,pn]=size(Prelabel);
YPrelabel= strings(pm,1);
for j=1:pm
    member=Prelabel(j);
    str1=strsplit(member{1,1},'_');
    YPrelabel(j)=str1{1};
end
totalnum= numel(YPrelabel);
disp(['totalnum = ',num2str(totalnum)]);
YTest=imds.Labels;
Testlabel=cellstr(YTest);
[pmm,pnn]=size(Testlabel);
YTestlabel=strings(pmm,1);
for k=1:pmm
    membert=Testlabel(k);
    str2=strsplit(membert{1,1},'_');
    YTestlabel(k)=str2{1};
end
accuracy = mean(YPrelabel==YTestlabel);
disp(['accuracy = ',num2str(accuracy)]);

classNames=["ADHD","Control"];
predictLabel =categorical(YPrelabel,classNames); 
actualLabel =categorical(YTestlabel,classNames);  
plotconfusion(actualLabel, predictLabel,'Googlenet Confusion Matrix');
xlabel = "Predicted Class";
ylabel="True Class";
title('ADHD Control Confusion Matrix');
textHandles = findobj(gcf, 'Type', 'text');
set(textHandles, 'FontName', 'Times New Roman',  'FontSize', 16, 'FontWeight', 'bold');
set(findall(gcf, 'Type', 'text'), 'FontSize', 16);


