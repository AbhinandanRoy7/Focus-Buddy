"""
AI Chatbot Class - Compatible with Assistant ALY Backend
Uses the same structure as Intent-Based-Chatbot-master
"""

import random
import numpy as np
import pickle
import json
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

class AIChatbot:
    def __init__(self, intents_file):
        try:
            nltk.data.find('tokenizers/punkt')
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('punkt')
            nltk.download('wordnet')
        
        self.lemmatizer = WordNetLemmatizer()
        self.intents = json.loads(open(intents_file).read())
        
        self.words = []
        self.classes = []
        self.documents = []
        self.ignore_letters = ['?', '!', '.', ',']
        
        try:
            self.load_model()
            print("Model loaded successfully!")
        except Exception as e:
            print(f"No existing model found or error loading: {e}")
            print("Creating a new model...")
            self.prepare_training_data()
            self.create_model()
        
        self.conversation_history = []
        
    def prepare_training_data(self):
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                word_list = nltk.word_tokenize(pattern)
                self.words.extend(word_list)
                self.documents.append((word_list, intent['tag']))
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])
        
        self.words = [self.lemmatizer.lemmatize(word.lower()) for word in self.words if word not in self.ignore_letters]
        self.words = sorted(list(set(self.words)))
        self.classes = sorted(list(set(self.classes)))
        
        print(f"Total patterns: {len(self.documents)}")
        print(f"Classes: {len(self.classes)}")
        print(f"Unique lemmatized words: {len(self.words)}")
    
    def create_training_data(self):
        training = []
        output_empty = [0] * len(self.classes)
        
        for document in self.documents:
            bag = []
            word_patterns = document[0]
            word_patterns = [self.lemmatizer.lemmatize(word.lower()) for word in word_patterns]
            
            for word in self.words:
                bag.append(1) if word in word_patterns else bag.append(0)
            
            output_row = list(output_empty)
            output_row[self.classes.index(document[1])] = 1
            
            training.append([bag, output_row])
        
        random.shuffle(training)
        training = np.array(training, dtype=object)
        
        X_train = list(training[:, 0])
        y_train = list(training[:, 1])
        
        return np.array(X_train), np.array(y_train)
    
    def create_model(self):
        X_train, y_train = self.create_training_data()
        
        self.model = Sequential()
        self.model.add(Dense(128, input_shape=(len(X_train[0]),), activation='relu'))
        self.model.add(Dropout(0.5))
        self.model.add(Dense(64, activation='relu'))
        self.model.add(Dropout(0.5))
        self.model.add(Dense(len(y_train[0]), activation='softmax'))
        
        sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
        self.model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
        
        self.model.fit(X_train, y_train, epochs=200, batch_size=5, verbose=1)
        
        self.save_model()
        
    def save_model(self):
        self.model.save('chatbot_model.h5')
        
        with open('words.pkl', 'wb') as f:
            pickle.dump(self.words, f)
            
        with open('classes.pkl', 'wb') as f:
            pickle.dump(self.classes, f)
    
    def load_model(self):
        self.model = load_model('chatbot_model.h5')
        
        with open('words.pkl', 'rb') as f:
            self.words = pickle.load(f)
            
        with open('classes.pkl', 'rb') as f:
            self.classes = pickle.load(f)
    
    def clean_up_sentence(self, sentence):
        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [self.lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words
    
    def create_bow(self, sentence):
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0] * len(self.words)
        
        for word in sentence_words:
            for i, w in enumerate(self.words):
                if w == word:
                    bag[i] = 1
        
        return np.array(bag)
    
    def predict_class(self, sentence):
        bow = self.create_bow(sentence)
        
        if not np.any(bow):
            return [{'intent': 'unknown', 'probability': '1.0'}]
        
        try:
            # Suppress TensorFlow warnings and use verbose=0
            import warnings
            import os
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
            warnings.filterwarnings('ignore')
            
            res = self.model.predict(np.array([bow]), verbose=0)[0]
            
            # Lower threshold to get more matches (0.15 instead of 0.25)
            ERROR_THRESHOLD = 0.15
            
            results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
            
            results.sort(key=lambda x: x[1], reverse=True)
            
            return_list = []
            for r in results:
                return_list.append({'intent': self.classes[r[0]], 'probability': str(r[1])})
            
            # If no results above threshold, return the top result anyway
            if not return_list:
                max_idx = np.argmax(res)
                return_list.append({'intent': self.classes[max_idx], 'probability': str(res[max_idx])})
            
            return return_list
        except Exception as e:
            print(f"Error in predict_class: {e}")
            # Return a default response
            if len(self.classes) > 0:
                return [{'intent': self.classes[0], 'probability': '0.5'}]
            return [{'intent': 'unknown', 'probability': '1.0'}]
    
    def get_response(self, intents_list, intents_json):
        if not intents_list:
            return "I'm not sure I understand. Could you rephrase that?"
            
        tag = intents_list[0]['intent']
        
        if tag == 'unknown':
            return "I'm still learning! Could you try asking in a different way?"
            
        list_of_intents = intents_json['intents']
        for i in list_of_intents:
            if i['tag'] == tag:
                response = random.choice(i['responses'])
                return response
        
        return "Something went wrong. Please try again."
    
    def process_input(self, user_input):
        if not hasattr(self, 'conversation_history'):
            self.conversation_history = []
        
        self.conversation_history.append(("user", user_input))
        
        try:
            predicted_intents = self.predict_class(user_input)
            
            if not predicted_intents:
                response = "I'm not sure I understand. Could you rephrase that?"
            else:
                response = self.get_response(predicted_intents, self.intents)
            
            # Ensure we have a valid response
            if not response or response.strip() == "":
                response = "I'm still learning! Could you try asking in a different way?"
            
            self.conversation_history.append(("bot", response))
            return response
        except Exception as e:
            error_msg = f"I encountered an error: {str(e)}"
            print(f"Error in process_input: {e}")
            if not hasattr(self, 'conversation_history'):
                self.conversation_history = []
            self.conversation_history.append(("bot", error_msg))
            return "I'm having trouble processing that. Please try again."
    
    def get_history(self):
        return self.conversation_history

