import torch
import torch.nn as nn
import torch.nn.functional as F

class Architect(nn.Module):
    """
    The Architect: A high-level, slow-thinking module that plans the narrative.
    It operates on a conceptual level, creating a "Narrative Blueprint" that guides the story.
    """
    def __init__(self, input_dim, hidden_dim, blueprint_dim):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim)
        self.to_blueprint = nn.Linear(hidden_dim, blueprint_dim)

    def forward(self, prompt_embedding, previous_state=None):
        # The Architect processes the initial prompt or the state of the last section.
        # Its output is the "Narrative Blueprint," a high-level plan for the Mason.
        output, new_state = self.rnn(prompt_embedding.unsqueeze(0), previous_state)
        blueprint = self.to_blueprint(output.squeeze(0))
        return blueprint, new_state

class Mason(nn.Module):
    """
    The Mason: A low-level, fast-acting module that crafts the text.
    It takes the Architect's blueprint and meticulously lays down each word.
    """
    def __init__(self, vocab_size, embed_dim, num_layers, num_heads, blueprint_dim):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_encoding = nn.Parameter(torch.randn(1, 512, embed_dim))
        
        # The Mason's core is a Transformer decoder, conditioned by the Architect's blueprint.
        self.transformer_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=embed_dim, nhead=num_heads)
            for _ in range(num_layers)
        ])
        self.to_vocab = nn.Linear(embed_dim, vocab_size)
        self.blueprint_projection = nn.Linear(blueprint_dim, embed_dim)

    def forward(self, input_tokens, blueprint):
        # The blueprint is projected to match the embedding dimension and added to the input.
        # This ensures the Mason's every thought is guided by the Architect's plan.
        token_embeds = self.token_embedding(input_tokens)
        blueprint_cond = self.blueprint_projection(blueprint).unsqueeze(1)
        
        # The blueprint conditions the input at every step.
        conditioned_input = token_embeds + blueprint_cond
        
        # Add positional information to give the Mason a sense of sequence.
        seq_len = conditioned_input.size(1)
        final_input = conditioned_input + self.positional_encoding[:, :seq_len, :]

        # The Transformer decoder generates the text, token by token.
        output = final_input
        for layer in self.transformer_layers:
            output = layer(output, output) # Self-attention
            
        return self.to_vocab(output)

class DigitalAuthor(nn.Module):
    """
    The Digital Author: The master class that orchestrates the creative process.
    It houses the Architect and the Mason, facilitating their dialogue to produce coherent text.
    """
    def __init__(self, architect, mason):
        super().__init__()
        self.architect = architect
        self.mason = mason

    def forward(self, prompt_embedding, input_tokens):
        # The creative process begins with the Architect's plan.
        blueprint, architect_state = self.architect(prompt_embedding)
        
        # The Mason then executes the plan, generating the text.
        logits = self.mason(input_tokens, blueprint)
        
        return logits, blueprint

def train_digital_author(model, data_loader, optimizer, num_epochs):
    """
    The Education: The training loop where the Digital Author learns its craft.
    This is a conceptual demonstration. A real implementation would require a sophisticated
    dataset and a more complex loss function for the Architect.
    """
    for epoch in range(num_epochs):
        total_loss = 0.0  # Initialize loss for the epoch.
        for prompt, text in data_loader:
            optimizer.zero_grad()
            
            # The model generates text based on the prompt.
            logits, blueprint = model(prompt, text)
            
            # --- The Mason's Education ---
            # The Mason learns to write fluently by predicting the next word.
            # This is the standard, tangible part of the training.
            mason_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), text.view(-1))
            
            # --- The Architect's Education (Conceptual) ---
            # This is the more abstract part of the training. The Architect must learn to create
            # effective blueprints. In a real-world scenario, this might involve a separate
            # "plan reconstruction" loss, where we try to encode a real paragraph into a
            # target blueprint and teach the Architect to generate similar ones.
            # For this example, we'll represent it as a placeholder.
            architect_loss = 0.0 # Placeholder for a more advanced loss
            
            # The total loss guides both the Architect and the Mason, teaching them to work in concert.
            epoch_loss = mason_loss + architect_loss
            epoch_loss.backward()
            optimizer.step()
            
            total_loss += epoch_loss.item()
            
        print(f"Epoch {epoch+1}, Average Loss: {total_loss / len(data_loader)}")

if __name__ == '__main__':
    # --- A Conceptual Demonstration ---
    # This block illustrates how the DigitalAuthor would be brought to life.

    # 1. Define the world of our model
    VOCAB_SIZE = 10000  # The size of our language
    EMBED_DIM = 256     # The richness of word meaning
    ARCHITECT_HIDDEN_DIM = 512 # The depth of the Architect's thought
    BLUEPRINT_DIM = 128 # The conciseness of the Architect's plan
    MASON_LAYERS = 4    # The number of layers in the Mason's workshop
    MASON_HEADS = 4     # The number of perspectives the Mason has

    # 2. Instantiate the creators
    architect = Architect(input_dim=EMBED_DIM, hidden_dim=ARCHITECT_HIDDEN_DIM, blueprint_dim=BLUEPRINT_DIM)
    mason = Mason(vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, num_layers=MASON_LAYERS, num_heads=MASON_HEADS, blueprint_dim=BLUEPRINT_DIM)
    digital_author = DigitalAuthor(architect, mason)

    # 3. Create a conceptual training task
    # Imagine a dataset where each item is a prompt and a corresponding story.
    # We'll simulate one batch of this data.
    # The prompt is a single vector representing the initial idea.
    dummy_prompt_embedding = torch.randn(1, EMBED_DIM)
    # The text is a sequence of token IDs.
    dummy_text = torch.randint(0, VOCAB_SIZE, (1, 100)) # Batch size 1, sequence length 100

    # A dummy data loader to provide this data for training.
    dummy_data_loader = [(dummy_prompt_embedding, dummy_text)]

    # 4. The tools for learning
    optimizer = torch.optim.Adam(digital_author.parameters(), lr=1e-4)

    # 5. The education begins
    print("Starting the conceptual education of the Digital Author...")
    train_digital_author(digital_author, dummy_data_loader, optimizer, num_epochs=1)
    print("Education complete. The Digital Author is ready to write.")
