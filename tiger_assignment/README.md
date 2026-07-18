# TIGER

Originally run on a university server in a conda environment. Instructions below are for Google Colab.

## Running on Colab

1. Create a folder in Google Drive (e.g. `tiger_assignment`) and upload the `tiger/` folder into it.
2. Open `tiger.ipynb` and set the runtime type to python3 and choose T4 GPU as the hardware.
3. In cell 3, uncomment and adjust the following to mount Drive and set the project directory:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   os.environ['TIGER_PROJECT_DIR'] = '/content/drive/MyDrive/tiger_assignment'
   sys.path.insert(0, "/content/drive/MyDrive/tiger_assignment")
   ```

   Replace `tiger_assignment` with the folder name you chose.

4. A Hugging Face token may be required, with access granted to the relevant model.

## What the notebook does

- Downloads and preprocesses the dataset
- Trains the RQ-VAE and the Transformer
- Evaluates on the test set across different beam sizes
