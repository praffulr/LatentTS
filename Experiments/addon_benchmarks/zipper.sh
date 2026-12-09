#!/bin/bash

path="/work/dlc2workfs3/jafaria-latent-tsf/LatentTSF/result/tsne"

model_name="iTransformer"

raw_observation="tsne_electricity_test_$model_name-latent_$model_name-orig_raw.png"
ae_encoding="tsne_electricity_test_$model_name-latent_$model_name-orig_$model_name-latent-ae.png"
observation_space="tsne_electricity_test_$model_name-latent_$model_name-orig_$model_name-orig.png"
latent_tsf="tsne_electricity_test_$model_name-latent_$model_name-orig_$model_name-latent.png"
output_name="$model_name-tsne.zip"


zip -j $output_name $path/$raw_observation $path/$ae_encoding $path/$observation_space $path/$latent_tsf