import streamlit as st
from tensorflow.keras.models import load_model
import pickle 
from tensorflow.keras.utils import pad_sequences
import numpy as np
model=load_model('model.h5')
with open('tokenizer.pkl','rb') as file:
    tokenize=pickle.load(file)
def predict_next_word(model,tokenize,text,max_len):
    token_list=tokenize.texts_to_sequences([text])[0]
    if len(token_list)>=max_len:
        token_list=token_list[-(max_len-1):]
    token_list=pad_sequences([token_list],maxlen=max_len-1,padding='pre')
    predicted=model.predict(token_list,verbose=0)
    pred_word_ind=np.argmax(predicted,axis=1)
    for word,index in tokenize.word_index.items():
        if index==pred_word_ind:
            return word
    return None
st.set_page_config(page_icon='Predict_next_word')
st.header('Welcome to Next word predictor!!!')
st.subheader('Think of something, i will guess the next word for you 😉❤')
with st.container(border=True):
    text=st.text_input(label='Text',value='Enter text here...')
    if st.button('Submit'):
        max_len=model.input_shape[1]+1
        word=predict_next_word(model,tokenize,text,max_len)
        print(word)
        st.header(f'here is the word😍: {word}')

