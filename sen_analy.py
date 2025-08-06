import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd

'''each item of class data will be a tuple containing a tensor of size max_length (an index for each word generated from token_to_index), 
and a 1 element tensor containing the corresponding label from labels_map'''
class data(Dataset):
    def __init__(self, texts, labels, vocab, token_to_index, tokenizer, max_length=10):
        self.texts = texts #list of all texts
        self.labels = labels #list of all sentiments for corresponding text
        self.vocab = vocab #list of all unique words
        self.token_to_index = token_to_index #a dictionary of vocab : index
        self.tokenizer = tokenizer #a function, not sure why this is here tho
        self.max_length = max_length #take first 10 words of text. if less, pad to 10
        
    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        label = self.labels[index]

        tokens = self.tokenizer(text)[:self.max_length]
        indices = [self.token_to_index.get(self.vocab.lookup(token), self.token_to_index['<unk>']) for token in tokens]
        if len(indices) < self.max_length:
            indices += [self.token_to_index['<pad>']] * (self.max_length - len(indices))
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.float32)

class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super(LSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0) 
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.ReLU = nn.ReLU()
    
    def forward(self, input):
        embedded = self.embedding(input)
        #return embedded
        _, (hidden, _)  = self.lstm(embedded)
        #return hidden
        dense = self.fc(hidden.squeeze(0))
        return dense
        # output = self.ReLU(dense)
        # return output
        
def main():
    predict = None
    if len(sys.argv) > 1:
        predict = sys.argv[1]

    train = pd.read_csv('/Users/joshuawang/Downloads/MLProj/sentimentAnalysis/train.csv')
    test = pd.read_csv('/Users/joshuawang/Downloads/MLProj/sentimentAnalysis/test.csv')

    train = train.dropna(subset=['text', 'sentiment'])
    test = test.dropna(subset=['text', 'sentiment'])

    #converts text columns to list
    train_texts = train['text'].tolist()
    test_texts = test['text'].tolist()

    #comverts sentiment columns to list
    string_train_labels = train['sentiment'].tolist()
    string_test_labels = test['sentiment'].tolist()

    #will be used to convert the vals of sentiment column to an int 
    labels_map = {'positive': 2.0,
                  'neutral': 1.0,
                  'negative': 0.0}
    
    #converts the sentimental val into int, and creates a list
    train_labels = [labels_map[label] for label in string_train_labels if label]
    test_labels = [labels_map[label] for label in string_test_labels if label]

    from nltk.tokenize import word_tokenize
    import nltk

    #uses tokenizer basic_english, also creates the vocab using generator
    nltk.download('punkt')
    tokenizer = word_tokenize

    def yield_tokens(texts):
        for text in texts:
            if not pd.isna(text):
                yield tokenizer(text)

    from nltk.lm import Vocabulary
    from itertools import chain

    #generates a list of all unique words
    tokens = list(chain.from_iterable(yield_tokens(train_texts)))

    #creates vocabulary (includes all different words of the file)
    specials = ['<pad>']
    vocab = Vocabulary(tokens + specials, unk_cutoff=1, unk_label='<unk>')
    token_to_index = {token: idx for idx, token in enumerate(vocab)}
    
    #creates the dataset instance then dataloader for future use
    train_ds = data(train_texts, train_labels, vocab, token_to_index, tokenizer)
    test_ds = data(test_texts, test_labels, vocab, token_to_index, tokenizer)

    #separates into batches
    #dont need a collate_fn since data class already pads
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True) #each loader has 2 elements: tensor (batch_size, max_length) and tensor (batch_size)
    test_loader = DataLoader(test_ds, batch_size=32)


    #model:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #embedding_dim should be the same size as max length attr in the dataset class
    model = LSTM(vocab_size=len(vocab), embedding_dim=30, hidden_dim=64, output_dim=1).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    model.load_state_dict(torch.load('sentiment_lstm_model.pth', map_location=device))

  
    if predict:
        inputs = pd.read_csv(predict)
        dataSet = inputs['PREDICT'].tolist()
        print(len(dataSet))
        print(dataSet)

        dataSet = data(dataSet, torch.full((len(dataSet),), -1, dtype=torch.long), vocab, token_to_index, tokenizer)
        dataLoader = DataLoader(dataSet)
  
        for id, (inputs, labels) in enumerate(dataLoader):
            outcome = model(inputs)
            if outcome > 1.33:
                print(f'line {id}: positive ({outcome.item()})')
            elif outcome < 0.66:
                 print(f'line {id}: negative ({outcome.item()})')
            else:
                print(f'line {id}: neutral ({outcome.item()})')
      
        raise SystemExit

    # Training parameters
    num_epochs = 100  # Number of epochs to train

    model.train()  
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for batch_idx, (inputs, labels) in enumerate(train_loader):
     
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            outputs = outputs.squeeze(1) 
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    predictions = []
    true_labels = []

    #cant determine accuracy well because generated are floats. need to convert using the map. also, remember its a 1 to 1 comparison, not one hot encoding
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            outputs = outputs.squeeze(1)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

    avg_test_loss = test_loss / len(test_loader)
    # accuracy = correct / total * 100
    print(f"\nTest Results:")
    print(f"Average Test Loss: {avg_test_loss:.4f}")
    # print(f"Accuracy: {accuracy:.2f}%")

    torch.save(model.state_dict(), '/Users/joshuawang/Downloads/MLProj/sentimentAnalysis/venv/sentiment_lstm_model.pth')
    
if __name__ == '__main__':
    import sys
    main()