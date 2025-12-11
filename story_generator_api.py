#!/usr/bin/env python3

from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import random
import re
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("Transformers not available, using fallback text generation")

generator = None
model_loaded = False

def load_dream_posts(animal: str) -> List[Dict]:
    json_file = f"dreams_{animal}_posts.json"
    if not os.path.exists(json_file):
        return []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        posts = json.load(f)
    
    return posts

def extract_text_elements(posts: List[Dict], animal: str, num_samples: int = 5) -> str:
    sampled_posts = random.sample(posts, min(num_samples, len(posts)))
    
    elements = []
    for post in sampled_posts:
        title = post.get('title', '').strip()
        body = post.get('body', '').strip()
        
        text = f"{title}. {body}" if title else body
        text = re.sub(r'ANNOUNCEMENT:.*?(?=\n\n|\n[A-Z])', '', text, flags=re.DOTALL)
        text = re.sub(r'I am a bot.*', '', text, flags=re.DOTALL)
        text = re.sub(r'https?://\S+', '', text)
        
        if text and len(text.strip()) > 30:
            text_lower = text.lower()
            if animal.lower() in text_lower or any(word in text_lower for word in [animal.lower() + 's', animal.lower() + 'es']):
                sentences = text.split('. ')
                relevant_sentences = []
                for sentence in sentences[:8]:
                    sentence_lower = sentence.lower()
                    if animal.lower() in sentence_lower or len(relevant_sentences) < 3:
                        relevant_sentences.append(sentence.strip())
                
                if relevant_sentences:
                    excerpt = '. '.join(relevant_sentences[:5]).strip()
                    if len(excerpt) > 30:
                        elements.append(excerpt)
    
    return ' '.join(elements)

def load_model():
    global generator, model_loaded
    
    if not TRANSFORMERS_AVAILABLE:
        logger.warning("Transformers library not available. Install with: pip install transformers torch")
        return False
    
    try:
        model_name = "gpt2"
        
        logger.info(f"Loading model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            device=-1
        )
        
        model_loaded = True
        logger.info("Model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        model_loaded = False
        return False

def generate_story_with_llm_two_animals(animal1: str, animal2: str, posts1: List[Dict], posts2: List[Dict]) -> str:
    if not model_loaded or generator is None:
        return None
    
    try:
        context1 = extract_text_elements(posts1, animal1, num_samples=8)
        context2 = extract_text_elements(posts2, animal2, num_samples=8)
        
        if not context1 or not context2:
            return None
        
        animal1_lower = animal1.lower()
        animal2_lower = animal2.lower()
        
        beginning_prompt = f"Once upon a time in a dream, a {animal1} lived in a magical world. {context1[:400]}. The {animal1} was "
        
        result1 = generator(
            beginning_prompt,
            max_length=200,
            num_return_sequences=1,
            temperature=0.85,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id,
            repetition_penalty=1.3
        )
        
        beginning_text = result1[0]['generated_text']
        if beginning_text.startswith(beginning_prompt):
            beginning_text = beginning_text[len(beginning_prompt):].strip()
        else:
            beginning_text = beginning_text.split(beginning_prompt)[-1].strip() if beginning_prompt in beginning_text else beginning_text
        
        middle_prompt = f"{beginning_text} One day, the {animal1} encountered a {animal2}. {context2[:400]}. The {animal1} and {animal2} "
        
        result2 = generator(
            middle_prompt,
            max_length=300,
            num_return_sequences=1,
            temperature=0.85,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id,
            repetition_penalty=1.3
        )
        
        middle_text = result2[0]['generated_text']
        if middle_text.startswith(middle_prompt):
            middle_text = middle_text[len(middle_prompt):].strip()
        else:
            middle_text = middle_text.split(middle_prompt)[-1].strip() if middle_prompt in middle_text else middle_text
        
        story_so_far = beginning_text + " " + middle_text
        word_count = len(story_so_far.split())
        
        continuation_count = 0
        while word_count < 500 and continuation_count < 4:
            adventure_prompt = f"{story_so_far} As their adventure continued, the {animal1} and {animal2} "
            
            result3 = generator(
                adventure_prompt,
                max_length=200,
                num_return_sequences=1,
                temperature=0.85,
                do_sample=True,
                pad_token_id=generator.tokenizer.eos_token_id,
                repetition_penalty=1.3
            )
            
            continuation_text = result3[0]['generated_text']
            if continuation_text.startswith(adventure_prompt):
                continuation_text = continuation_text[len(adventure_prompt):].strip()
            elif adventure_prompt in continuation_text:
                continuation_text = continuation_text.split(adventure_prompt)[-1].strip()
            else:
                continuation_text = continuation_text[len(story_so_far):].strip() if len(continuation_text) > len(story_so_far) else continuation_text
            
            if continuation_text and len(continuation_text.strip()) > 20:
                story_so_far += " " + continuation_text
                word_count = len(story_so_far.split())
                continuation_count += 1
            else:
                break
        
        ending_prompt = f"{story_so_far} In the end, the {animal1} and {animal2} "
        
        result4 = generator(
            ending_prompt,
            max_length=150,
            num_return_sequences=1,
            temperature=0.8,
            do_sample=True,
            pad_token_id=generator.tokenizer.eos_token_id,
            repetition_penalty=1.3
        )
        
        ending_text = result4[0]['generated_text']
        if ending_prompt in ending_text:
            ending_text = ending_text.split(ending_prompt)[-1].strip()
        else:
            ending_text = ending_text[len(story_so_far):].strip() if len(ending_text) > len(story_so_far) else ending_text
        
        if ending_text and len(ending_text.strip()) > 10:
            story_so_far += " " + ending_text
        
        final_story = story_so_far.strip()
        text_lower = final_story.lower()
        
        if animal1_lower not in text_lower or animal2_lower not in text_lower:
            return None
        
        final_word_count = len(final_story.split())
        
        if final_word_count < 400:
            additional_prompt = f"{final_story} Throughout their journey together, the {animal1} and {animal2} learned that "
            result5 = generator(
                additional_prompt,
                max_length=200,
                num_return_sequences=1,
                temperature=0.85,
                do_sample=True,
                pad_token_id=generator.tokenizer.eos_token_id,
                repetition_penalty=1.3
            )
            additional_text = result5[0]['generated_text']
            if additional_prompt in additional_text:
                additional_text = additional_text.split(additional_prompt)[-1].strip()
                if additional_text and len(additional_text.strip()) > 20:
                    final_story += " " + additional_text
        
        sentences = final_story.split('. ')
        cleaned_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if sent and len(sent) > 5:
                cleaned_sentences.append(sent)
        
        story = '. '.join(cleaned_sentences).strip()
        
        while story.endswith('..'):
            story = story[:-1].strip()
        
        if not story.endswith('.'):
            story += '.'
        
        return story
            
    except Exception as e:
        logger.error(f"Error generating story with LLM: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_story_fallback_two_animals(animal1: str, animal2: str, posts1: List[Dict], posts2: List[Dict]) -> str:
    if not posts1 or not posts2:
        return f"In my dream, I encountered a {animal1} and a {animal2}."
    
    num_samples1 = min(10, len(posts1))
    num_samples2 = min(10, len(posts2))
    sampled_posts1 = random.sample(posts1, num_samples1)
    sampled_posts2 = random.sample(posts2, num_samples2)
    
    transitions_beginning = [
        f"One magical evening, a beautiful {animal1} was wandering through a mystical forest filled with glowing trees. The air shimmered with stardust as ",
        f"Once upon a time in a dream, a graceful {animal1} was exploring an enchanted meadow where flowers sang softly in the breeze. As twilight fell, ",
        f"In this beautiful dream, a gentle {animal1} was journeying across a starlit field where the moon cast silver shadows. The night whispered secrets and ",
        f"As the dream unfolded, a majestic {animal1} was walking along a shimmering path that seemed to lead to another world. With each step, "
    ]
    
    transitions_middle = [
        f"the {animal1} noticed something moving in the distance. It was a {animal2}, who approached with curiosity gleaming in its eyes. The {animal1} and {animal2} decided to explore together, ",
        f"the {animal1} heard a soft sound and turned to see a {animal2} watching from nearby. There was an instant connection, and the {animal1} and {animal2} began to understand each other. As they spent time together, ",
        f"something wonderful happened. A {animal2} appeared, and the {animal1} felt a strange sense of familiarity. The {animal1} and {animal2} formed an unlikely friendship, and ",
        f"the {animal1} spotted a {animal2} standing at the edge of a glowing lake. Their eyes met, and without words, they knew they were meant to be companions. The {animal1} and {animal2} embarked on an adventure together, "
    ]
    
    transitions_adventure = [
        f"They traveled through winding paths where ",
        f"As they journeyed deeper into the dream world, ",
        f"Together they discovered hidden places where ",
        f"Along their path, they encountered wonders such as ",
        f"During their adventure, the {animal1} and {animal2} experienced moments where "
    ]
    
    transitions_end = [
        f"As they continued their journey, both the {animal1} and {animal2} realized that ",
        f"Together they discovered that in this dream realm, ",
        f"In their shared dream, the {animal1} and {animal2} learned that ",
        f"Their adventure led them to realize that friendship between different beings like a {animal1} and {animal2} could create ",
        f"As the dream deepened, the {animal1} and {animal2} found that their bond had created "
    ]
    
    def extract_animal_focused_excerpt(post, animal, max_sentences=8):
        title = post.get('title', '').strip()
        body = post.get('body', '').strip()
        text = f"{title}. {body}" if title else body
        text = re.sub(r'ANNOUNCEMENT:.*?(?=\n\n|\n[A-Z])', '', text, flags=re.DOTALL)
        text = re.sub(r'I am a bot.*', '', text, flags=re.DOTALL)
        text = re.sub(r'https?://\S+', '', text)
        
        text_lower = text.lower()
        animal_lower = animal.lower()
        
        if animal_lower not in text_lower:
            return ""
        
        sentences = text.split('. ')
        relevant_sentences = []
        for sentence in sentences[:max_sentences + 5]:
            sentence_lower = sentence.lower()
            if animal_lower in sentence_lower or len(relevant_sentences) < 5:
                sentence_clean = sentence.strip()
                if len(sentence_clean) > 20:
                    relevant_sentences.append(sentence_clean)
                if len(relevant_sentences) >= max_sentences:
                    break
        
        if relevant_sentences:
            excerpt = '. '.join(relevant_sentences).strip()
            if len(excerpt) > 50:
                return excerpt
        return ""
    
    story_parts = []
    
    beginning = random.choice(transitions_beginning)
    story_parts.append(beginning)
    
    excerpt1 = extract_animal_focused_excerpt(sampled_posts1[0], animal1, max_sentences=7)
    if excerpt1:
        story_parts.append(excerpt1)
    
    if len(sampled_posts1) > 1:
        excerpt1b = extract_animal_focused_excerpt(sampled_posts1[1], animal1, max_sentences=6)
        if excerpt1b:
            story_parts.append(excerpt1b)
    
    if len(sampled_posts1) > 2:
        excerpt1c = extract_animal_focused_excerpt(sampled_posts1[2], animal1, max_sentences=5)
        if excerpt1c:
            story_parts.append(excerpt1c)
    
    middle_transition = random.choice(transitions_middle)
    story_parts.append(middle_transition)
    
    excerpt2 = extract_animal_focused_excerpt(sampled_posts2[0], animal2, max_sentences=7)
    if excerpt2:
        story_parts.append(excerpt2)
    
    if len(sampled_posts2) > 1:
        excerpt2b = extract_animal_focused_excerpt(sampled_posts2[1], animal2, max_sentences=6)
        if excerpt2b:
            story_parts.append(excerpt2b)
    
    if len(sampled_posts2) > 2:
        excerpt2c = extract_animal_focused_excerpt(sampled_posts2[2], animal2, max_sentences=5)
        if excerpt2c:
            story_parts.append(excerpt2c)
    
    adventure_transition = random.choice(transitions_adventure)
    story_parts.append(adventure_transition)
    
    if len(sampled_posts1) > 3:
        excerpt1d = extract_animal_focused_excerpt(sampled_posts1[3], animal1, max_sentences=4)
        if excerpt1d:
            story_parts.append(excerpt1d)
    
    if len(sampled_posts2) > 3:
        excerpt2d = extract_animal_focused_excerpt(sampled_posts2[3], animal2, max_sentences=4)
        if excerpt2d:
            story_parts.append(excerpt2d)
    
    if len(sampled_posts1) > 4:
        excerpt1e = extract_animal_focused_excerpt(sampled_posts1[4], animal1, max_sentences=4)
        if excerpt1e:
            story_parts.append(excerpt1e)
    
    if len(sampled_posts2) > 4:
        excerpt2e = extract_animal_focused_excerpt(sampled_posts2[4], animal2, max_sentences=4)
        if excerpt2e:
            story_parts.append(excerpt2e)
    
    adventure_transition2 = random.choice(transitions_adventure)
    story_parts.append(adventure_transition2)
    
    if len(sampled_posts1) > 5:
        excerpt1f = extract_animal_focused_excerpt(sampled_posts1[5], animal1, max_sentences=3)
        if excerpt1f:
            story_parts.append(excerpt1f)
    
    if len(sampled_posts2) > 5:
        excerpt2f = extract_animal_focused_excerpt(sampled_posts2[5], animal2, max_sentences=3)
        if excerpt2f:
            story_parts.append(excerpt2f)
    
    end_transition = random.choice(transitions_end)
    story_parts.append(end_transition)
    
    if len(sampled_posts1) > 6 or len(sampled_posts2) > 6:
        if len(sampled_posts1) > 6:
            excerpt1g = extract_animal_focused_excerpt(sampled_posts1[6], animal1, max_sentences=3)
            if excerpt1g:
                story_parts.append(excerpt1g)
        
        if len(sampled_posts2) > 6:
            excerpt2g = extract_animal_focused_excerpt(sampled_posts2[6], animal2, max_sentences=3)
            if excerpt2g:
                story_parts.append(excerpt2g)
    
    story_parts.append(f"magic that would last forever. As they journeyed through the dream world, the {animal1} and {animal2} encountered many more wonders. They explored enchanted forests where trees whispered ancient secrets, crossed bridges made of starlight, and discovered hidden valleys filled with glowing flowers. Each moment brought them closer together, and their friendship grew stronger with every adventure they shared. The {animal1} taught the {animal2} about patience and wisdom, while the {animal2} showed the {animal1} the joy of playfulness and spontaneity. Together they faced challenges, celebrated victories, and supported each other through difficult moments. And so, as the dream began to fade, the {animal1} and {animal2} knew they had shared something truly special. They had created a story of friendship and wonder that would live on in their memories forever. The {animal1} smiled, and the {animal2} nodded, and together they understood that some dreams are meant to be remembered, and some friendships are meant to last beyond the boundaries of dreams and reality.")
    
    story = '. '.join([part for part in story_parts if part and part.strip()])
    
    word_count = len(story.split())
    while word_count < 500 and (len(sampled_posts1) > 7 or len(sampled_posts2) > 7):
        additional_context = []
        
        if len(sampled_posts1) > 7:
            extra1 = extract_animal_focused_excerpt(sampled_posts1[7], animal1, max_sentences=4)
            if extra1:
                additional_context.append(extra1)
            if len(sampled_posts1) > 8:
                extra1b = extract_animal_focused_excerpt(sampled_posts1[8], animal1, max_sentences=3)
                if extra1b:
                    additional_context.append(extra1b)
        
        if len(sampled_posts2) > 7:
            extra2 = extract_animal_focused_excerpt(sampled_posts2[7], animal2, max_sentences=4)
            if extra2:
                additional_context.append(extra2)
            if len(sampled_posts2) > 8:
                extra2b = extract_animal_focused_excerpt(sampled_posts2[8], animal2, max_sentences=3)
                if extra2b:
                    additional_context.append(extra2b)
        
        if additional_context:
            story = '. '.join([story] + additional_context)
            word_count = len(story.split())
            if len(sampled_posts1) > 9 and len(sampled_posts2) > 9:
                break
        else:
            break
    
    story = story.strip()
    if story and not story.endswith('.'):
        story += '.'
    
    if not story or story == '.':
        return f"In my dream, I encountered a beautiful {animal1} wandering through an enchanted forest. As I watched, a graceful {animal2} appeared and approached the {animal1}. They looked at each other with understanding, and together they began to explore the dream world. The {animal1} led the way through glowing meadows, while the {animal2} followed, their steps in perfect harmony. They discovered secret places filled with starlight and magic, sharing moments of wonder and joy. As the dream continued, the {animal1} and {animal2} formed a deep bond, teaching each other about their different worlds. When morning approached, they knew their time together was ending, but the friendship they had created would live on forever in their hearts. The {animal1} and {animal2} had shared something truly magical, a dream that would be remembered always."
    
    return story

@app.route('/generate_story', methods=['POST'])
def generate_story():
    try:
        data = request.get_json()
        animal1 = data.get('animal1')
        animal2 = data.get('animal2')
        
        if not animal1 or not animal2:
            return jsonify({'error': 'Both animal1 and animal2 are required'}), 400
        
        posts1 = load_dream_posts(animal1)
        posts2 = load_dream_posts(animal2)
        
        if not posts1 or not posts2:
            return jsonify({'error': f'No posts found for {animal1} or {animal2}'}), 404
        
        if model_loaded:
            story = generate_story_with_llm_two_animals(animal1, animal2, posts1, posts2)
            if story:
                return jsonify({
                    'story': story,
                    'method': 'llm'
                })
        
        story = generate_story_fallback_two_animals(animal1, animal2, posts1, posts2)
        return jsonify({
            'story': story,
            'method': 'fallback'
        })
        
    except Exception as e:
        logger.error(f"Error in generate_story: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'transformers_available': TRANSFORMERS_AVAILABLE
    })

if __name__ == '__main__':
    print("Starting Story Generator API Server...")
    print("Loading text generation model...")
    
    load_model()
    
    if not model_loaded:
        print("LLM model not loaded. Using fallback text generation.")
        print("To use LLM generation, install transformers: pip install transformers torch")
    else:
        print("LLM model loaded and ready!")
    
    print("\nStarting server on http://localhost:5001")
    print("Available endpoints:")
    print("  POST /generate_story - Generate story for two animals")
    print("  GET  /health - Health check")
    print()
    
    app.run(host='0.0.0.0', port=5001, debug=True)
