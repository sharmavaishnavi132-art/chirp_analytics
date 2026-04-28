# Import required libraries
from flask import Flask , render_template , url_for , request , redirect, flash, session
from flask_sqlalchemy import SQLAlchemy
from  datetime import datetime
from werkzeug.security import generate_password_hash , check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import os
import pickle
import sys


# Add the main project folder to path (so we can import prediction file)
sys.path.append(os.path.join(os.getcwd(), 'bird_classification-main'))

# Import prediction functions
from predict_bird_species import predict_species, log_debug

# Create Flask app
app = Flask(__name__) 

# File upload configuration
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac'}

# Create uploads folder if it doesn't exist
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Load trained ML model from pickle file
MODEL_PATH = os.path.join('bird_classification-main', 'bird_classifier_model.pkl')
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)


# Function to check allowed file types
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Database configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.secret_key = 'secret_key'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# User model (table)
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(50), unique=True)
    password = db.Column(db.String(100))
    is_admin = db.Column(db.Boolean, default=False)

class Classification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(100), nullable=False)
    predicted_species = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    user = db.relationship('User', backref=db.backref('classifications', lazy=True))

class ContactQuery(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(50))
    message = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class PageVisit(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    path = db.Column(db.String(200))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)

# Create database tables
with app.app_context():
    db.create_all()

# Track page visits globally
@app.before_request
def track_visits():
    allowed_static = request.path.startswith('/static') or request.path.startswith('/uploads')
    if not allowed_static:
        user_id = session.get('user_id')
        new_visit = PageVisit(path=request.path, user_id=user_id)
        db.session.add(new_visit)
        try:
            db.session.commit()
        except:
            db.session.rollback()

# Home page
@app.route('/')
def home():
    return render_template('home.html')

# Login required decorator (protect routes)
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# Admin required decorator
def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page', 'error')
            return redirect(url_for('login'))
        if not session.get('is_admin'):
            flash('Admin access required.', 'error')
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated

# Login route
@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        # Check if user exists
        user = User.query.filter_by(email=email).first()

        # Verify password
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            
            # Auto-assign admin to the official email
            if user.email == 'hello@chirpanalyticss.com' and not user.is_admin:
                user.is_admin = True
                db.session.commit()
            session['is_admin'] = user.is_admin
            flash('Signin successful', 'success')
            
            if user.is_admin:
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('home'))
        else:
            flash('Invalid email or password', 'error')
            return redirect(url_for('login'))
    return render_template('login.html')

# Register route
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        # Basic validations
        if not name or len(name.strip()) < 2:
            flash('name must be atleast 2 character long','error')
            return redirect(url_for('register'))

        if not email or '@' not in email:
            flash('Invalid email','error')
            return redirect(url_for('register'))

        # Password validation
        if (not password or len(password) < 8 or 
            not any(char.isalpha() for char in password) or 
            not any(char.isdigit() for char in password) or 
            not any(not char.isalnum() for char in password)):
            flash('Password must be strong','error')
            return redirect(url_for('register'))

        if confirm_password != password:
            flash('Passwords do not match','error')
            return redirect(url_for('register'))

        # Check if user already exists
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('Email already exists. Please login.','error')
            return redirect(url_for('register'))

        # Hash password for security
        hashed_password = generate_password_hash(password)

        # Create new user
        new_user = User(
            name=name.strip(),
            email=email.strip(),
            password=hashed_password
        )

        try:
            db.session.add(new_user)
            db.session.commit()
            flash('Registration successful. Proceed to login','success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Error during registration','error')
            return redirect(url_for('register'))

    return render_template('register.html')

# Logout route
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('user_name', None)
    flash('Logout successful','success')
    return redirect(url_for('home'))

# Serve uploaded audio files
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Bird classification route (main feature)
@app.route('/classification', methods=['GET', 'POST'])
@login_required
def classification():
    results = None

    if request.method == 'POST':

        # Check file exists in request
        if 'file' not in request.files:
            flash('No file part', 'error')
            return redirect(request.url)

        file = request.files['file']

        # Check file selected
        if file.filename == '':
            flash('No selected file', 'error')
            return redirect(request.url)

        # Check file type
        if file and allowed_file(file.filename):

            # Save file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            try:
                log_debug(f"Starting analysis for: {filename}")

                # Predict bird species
                prediction_results = predict_species(model, filepath)

                log_debug(f"Analysis successful for: {filename}")

                # Format results for frontend
                results = {
                    'predicted_species': prediction_results['predicted_species'],
                    'confidence': float(prediction_results['confidence']),
                    'num_windows': int(prediction_results['num_windows']),
                    'audio_url': url_for('uploaded_file', filename=filename),

                    # Top 5 probabilities
                    'top_probabilities': sorted(
                        [(species, float(prob)) for species, prob in prediction_results['class_probabilities'].items()],
                        key=lambda x: x[1],
                        reverse=True
                    )[:5]
                }
                # Save to database
                try:
                    user_id = session.get('user_id')
                    if user_id:
                        new_classification = Classification(
                            user_id=user_id,
                            filename=filename,
                            predicted_species=results['predicted_species'],
                            confidence=results['confidence']
                        )
                        db.session.add(new_classification)
                        db.session.commit()
                        log_debug(f"SUCCESS: Saved classification to DB for user {user_id}: {filename}")
                    else:
                        log_debug("WARNING: No user_id in session, skipping DB save")
                except Exception as db_e:
                    log_debug(f"DATABASE ERROR: {str(db_e)}")
                    db.session.rollback()


                flash('Analysis complete!', 'success')

            except Exception as e:
                flash(f'Error analyzing audio: {str(e)}', 'error')

    return render_template('classification.html', results=results)

@app.route('/about')
def about():
    return render_template('about.html')
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        if name and email and message:
            query = ContactQuery(name=name, email=email, message=message)
            db.session.add(query)
            try:
                db.session.commit()
                flash('Your message has been sent successfully!', 'success')
            except Exception as e:
                db.session.rollback()
                flash('An error occurred. Please try again.', 'error')
        else:
            flash('Please fill out all fields.', 'error')
        return redirect(url_for('contact'))
    return render_template('contact.html')

@app.route('/admin')
@admin_required
def admin_dashboard():
    # Gather statistics
    total_users = User.query.count()
    total_classifications = Classification.query.count()
    total_queries = ContactQuery.query.count()
    total_visits = PageVisit.query.count()

    # Get recent records
    recent_users = User.query.order_by(User.id.desc()).limit(10).all()
    recent_classifications = Classification.query.order_by(Classification.timestamp.desc()).limit(10).all()
    queries = ContactQuery.query.order_by(ContactQuery.timestamp.desc()).all()

    return render_template('admin.html', 
                          total_users=total_users, 
                          total_classifications=total_classifications, 
                          total_queries=total_queries,
                          total_visits=total_visits,
                          recent_users=recent_users,
                          recent_classifications=recent_classifications,
                          queries=queries)
# Detailed bird data
BIRD_DETAILS = {
    'european robin': {
        'name': 'European Robin',
        'scientific_name': 'Erithacus rubecula',
        'tag': 'Common Forest Bird',
        'description': 'Famous for its vibrant orange breast and complex, flute-like melodic songs. It is a friendly garden visitor across Europe.',
        'habitat': 'Woodlands, gardens, and hedgerows.',
        'diet': 'Insects, worms, and berries.',
        'fun_fact': 'Robins are highly territorial and will defend their area aggressively against other robins.',
        'image': 'https://i0.wp.com/www.birdbaron.com/wp-content/uploads/2020/12/European-robin.jpg?resize=1200%2C628&ssl=1',
        'frequency': '2.0-8.5 kHz'
    },
    'song thrush': {
        'name': 'Song Thrush',
        'scientific_name': 'Turdus philomelos',
        'tag': 'Songbird',
        'description': 'Known for repeating musical phrases, often heard in gardens and woodlands. Its song is one of the most beautiful in the avian world.',
        'habitat': 'Forests, gardens, and parks.',
        'diet': 'Snails, earthworms, and fruit.',
        'fun_fact': 'The Song Thrush is famous for using a stone as an "anvil" to break open snail shells.',
        'image': 'https://images.unsplash.com/photo-1444464666168-49d633b86797?q=80&w=1000',
        'frequency': '1.5-6.0 kHz'
    },
    'common nightingale': {
        'name': 'Common Nightingale',
        'scientific_name': 'Luscinia megarhynchos',
        'tag': 'Rare Species',
        'description': 'Renowned for being one of the most beautiful and complex singers in nature. They are often heard singing at night.',
        'habitat': 'Dense bushes and thickets.',
        'diet': 'Insects and berries.',
        'fun_fact': 'A male nightingale can have a repertoire of over 200 different phrases and songs.',
        'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/6/6f/Luscinia_megarhynchos_-_Common_nightingale_-_Nachtegaal.jpg/500px-Luscinia_megarhynchos_-_Common_nightingale_-_Nachtegaal.jpg',
        'frequency': '1.0-5.5 kHz'
    },
    'great tit': {
        'name': 'Great Tit',
        'scientific_name': 'Parus major',
        'tag': 'Active Garden Bird',
        'description': 'A large tit with a black head and white cheeks. It has a distinctive "teacher-teacher" song.',
        'habitat': 'Woodlands, parks, and gardens.',
        'diet': 'Seeds, nuts, and insects.',
        'fun_fact': 'Great Tits are known for their intelligence and ability to learn new behaviors, like opening milk bottles.',
        'image': 'https://images.unsplash.com/photo-1591584250171-0414592358fb?q=80&w=1000',
        'frequency': '2.0-7.0 kHz'
    },
    'common starling': {
        'name': 'Common Starling',
        'scientific_name': 'Sturnus vulgaris',
        'tag': 'Mimicry Specialist',
        'description': 'Highly social birds known for their stunning murmurations and ability to mimic sounds, including other birds and even car alarms.',
        'habitat': 'Urban areas, grasslands, and woodlands.',
        'diet': 'Insects, fruits, and seeds.',
        'fun_fact': 'Starlings can mimic the songs of over 20 other bird species.',
        'image': 'https://images.unsplash.com/photo-1612170153139-6f881ff067e0?q=80&w=1000',
        'frequency': '0.5-8.0 kHz'
    },
    'blackbird': {
    'name': 'Blackbird',
    'scientific_name': 'Turdus merula',
    'tag': 'Common Garden Bird',
    'description': 'A familiar garden bird with glossy black plumage and a yellow bill. Known for its beautiful, melancholic song, often heard at dawn and dusk.',
    'habitat': 'Gardens, parks, woodlands, and hedgerows.',
    'diet': 'Insects, earthworms, berries, and fruit.',
    'fun_fact': 'Blackbirds are famously bold and have adapted well to urban environments.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/f/f8/Common_Blackbird_male.jpg/800px-Common_Blackbird_male.jpg',
    'frequency': '2.0-7.5 kHz'
    },
    'bubo_flammeus': {
    'name': 'Short-eared Owl',
    'scientific_name': 'Asio flammeus',
    'tag': 'Grassland Owl',
    'description': 'A medium-sized owl with mottled brown plumage, pale underparts, and striking yellow eyes. Often seen flying low over open fields during the day.',
    'habitat': 'Grasslands, marshes, and open countryside.',
    'diet': 'Small mammals, especially voles and mice.',
    'fun_fact': 'Unlike most owls, it is often active during daylight hours.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/5/5c/Asio_flammeus_-short-eared_owl.jpg/800px-Asio_flammeus_-short-eared_owl.jpg',
    'frequency': '0.5-2 kHz'
},

'parus_palustris': {
    'name': 'Marsh Tit',
    'scientific_name': 'Poecile palustris',
    'tag': 'Woodland Bird',
    'description': 'A small bird with a glossy black cap, pale cheeks, and soft brown body. Often confused with the Willow Tit.',
    'habitat': 'Deciduous woodlands, parks, and gardens.',
    'diet': 'Insects, seeds, and nuts.',
    'fun_fact': 'It stores food in bark crevices to eat later.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/0f/Poecile_palustris_01.jpg/800px-Poecile_palustris_01.jpg',
    'frequency': '3-6 kHz'
},

'acrocephalus_schoenobaenus': {
    'name': 'Sedge Warbler',
    'scientific_name': 'Acrocephalus schoenobaenus',
    'tag': 'Wetland Songbird',
    'description': 'A small brown bird with a distinctive pale eyebrow stripe and a chattering, varied song.',
    'habitat': 'Reed beds, wetlands, and marshy areas.',
    'diet': 'Insects and spiders.',
    'fun_fact': 'Its song often includes mimicry of other bird species.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/3c/Acrocephalus_schoenobaenus.jpg/800px-Acrocephalus_schoenobaenus.jpg',
    'frequency': '2-8 kHz'
},

'alauda_arvensis': {
    'name': 'Eurasian Skylark',
    'scientific_name': 'Alauda arvensis',
    'tag': 'Farmland Bird',
    'description': 'A brown-streaked bird known for its long, melodious song delivered in flight.',
    'habitat': 'Open farmland, grasslands, and meadows.',
    'diet': 'Seeds and insects.',
    'fun_fact': 'It can sing continuously for several minutes while hovering high in the sky.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/5/5e/Alauda_arvensis.jpg/800px-Alauda_arvensis.jpg',
    'frequency': '2-6 kHz'
},

'anthus_pratensis': {
    'name': 'Meadow Pipit',
    'scientific_name': 'Anthus pratensis',
    'tag': 'Grassland Bird',
    'description': 'A small, slender bird with streaked brown plumage and a thin bill.',
    'habitat': 'Grasslands, moorlands, and open fields.',
    'diet': 'Insects and small invertebrates.',
    'fun_fact': 'Often performs a parachuting display flight during breeding.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/2/2f/Anthus_pratensis.jpg/800px-Anthus_pratensis.jpg',
    'frequency': '3-7 kHz'
},

'anthus_trivialis': {
    'name': 'Tree Pipit',
    'scientific_name': 'Anthus trivialis',
    'tag': 'Woodland Edge Bird',
    'description': 'Similar to the Meadow Pipit but prefers trees and has a more musical song.',
    'habitat': 'Open woodlands and forest edges.',
    'diet': 'Insects and spiders.',
    'fun_fact': 'Performs a distinctive song flight, gliding down with outstretched wings.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8d/Anthus_trivialis.jpg/800px-Anthus_trivialis.jpg',
    'frequency': '3-6 kHz'
},

'apus_apus': {
    'name': 'Common Swift',
    'scientific_name': 'Apus apus',
    'tag': 'Aerial Bird',
    'description': 'A fast-flying bird with long, curved wings and a streamlined body, spending most of its life in the air.',
    'habitat': 'Urban areas, cliffs, and open skies.',
    'diet': 'Flying insects.',
    'fun_fact': 'It can stay airborne for months without landing.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/3d/Apus_apus.jpg/800px-Apus_apus.jpg',
    'frequency': '2-10 kHz'
},
'calidris_alpina': {
    'name': 'Dunlin',
    'scientific_name': 'Calidris alpina',
    'tag': 'Shorebird',
    'description': 'A small wading bird with a slender bill and black belly patch during breeding season. Often seen in large flocks along coastlines.',
    'habitat': 'Coastal mudflats, estuaries, and wetlands.',
    'diet': 'Insects, crustaceans, and small mollusks.',
    'fun_fact': 'Dunlins migrate long distances between Arctic breeding grounds and warmer wintering areas.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/5/5b/Calidris_alpina.jpg/800px-Calidris_alpina.jpg',
    'frequency': '2-6 kHz'
},

'caprimulgus_europaeus': {
    'name': 'European Nightjar',
    'scientific_name': 'Caprimulgus europaeus',
    'tag': 'Nocturnal Bird',
    'description': 'A cryptically colored bird active at night, with long wings and a soft, churring call.',
    'habitat': 'Open woodlands, heathlands, and scrub areas.',
    'diet': 'Flying insects like moths and beetles.',
    'fun_fact': 'It is often called a “goatsucker” due to old myths that it drank milk from goats.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/3b/Caprimulgus_europaeus.jpg/800px-Caprimulgus_europaeus.jpg',
    'frequency': '1-3 kHz'
},

'certhia_familiaris': {
    'name': 'Eurasian Treecreeper',
    'scientific_name': 'Certhia familiaris',
    'tag': 'Woodland Bird',
    'description': 'A small, brown bird with a thin curved bill, often seen climbing tree trunks in search of insects.',
    'habitat': 'Forests, woodlands, and parks.',
    'diet': 'Insects and spiders found in tree bark.',
    'fun_fact': 'It spirals up tree trunks and flies down to the base of another tree to start again.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/7/7c/Certhia_familiaris.jpg/800px-Certhia_familiaris.jpg',
    'frequency': '4-8 kHz'
},

'chloris_chloris': {
    'name': 'European Greenfinch',
    'scientific_name': 'Chloris chloris',
    'tag': 'Garden Bird',
    'description': 'A stocky finch with greenish plumage and flashes of yellow on the wings and tail.',
    'habitat': 'Gardens, hedgerows, and farmland.',
    'diet': 'Seeds, berries, and occasionally insects.',
    'fun_fact': 'Its wheezing song and twittering calls are commonly heard in gardens.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/4c/Chloris_chloris.jpg/800px-Chloris_chloris.jpg',
    'frequency': '2-5 kHz'
},

'columba_livia': {
    'name': 'Rock Pigeon',
    'scientific_name': 'Columba livia',
    'tag': 'Urban Bird',
    'description': 'A familiar city bird with grey plumage, iridescent neck feathers, and strong homing ability.',
    'habitat': 'Cities, cliffs, and urban structures.',
    'diet': 'Seeds, grains, and human food scraps.',
    'fun_fact': 'Rock pigeons were domesticated thousands of years ago and are excellent navigators.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/Columba_livia.jpg/800px-Columba_livia.jpg',
    'frequency': '0.5-2 kHz'
},
'delichon_urbicum': {
    'name': 'Common House Martin',
    'scientific_name': 'Delichon urbicum',
    'tag': 'Aerial Bird',
    'description': 'A small migratory bird with glossy blue-black upperparts and white underparts. Known for building mud nests under eaves of buildings.',
    'habitat': 'Urban areas, cliffs, and open countryside.',
    'diet': 'Flying insects.',
    'fun_fact': 'They build cup-shaped nests using mud pellets and often nest in colonies.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/4a/Delichon_urbicum.jpg/800px-Delichon_urbicum.jpg',
    'frequency': '3-7 kHz'
},

'emberiza_citrinella': {
    'name': 'Yellowhammer',
    'scientific_name': 'Emberiza citrinella',
    'tag': 'Farmland Bird',
    'description': 'A bright yellow bunting with brown streaks on its back. Males are especially vibrant during breeding season.',
    'habitat': 'Farmland, hedgerows, and open countryside.',
    'diet': 'Seeds and insects.',
    'fun_fact': 'Its song is often described as sounding like “a little bit of bread and no cheese.”',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/0/0c/Emberiza_citrinella.jpg/800px-Emberiza_citrinella.jpg',
    'frequency': '2-5 kHz'
},
'lagopus_lagopus': {
    'name': 'Willow Ptarmigan',
    'scientific_name': 'Lagopus lagopus',
    'tag': 'Cold Region Bird',
    'description': 'A medium-sized bird that changes plumage with the seasons—brown in summer and pure white in winter for camouflage in snow.',
    'habitat': 'Arctic tundra, moorlands, and boreal forests.',
    'diet': 'Buds, leaves, berries, and small insects.',
    'fun_fact': 'Its feathered feet act like natural snowshoes, helping it walk on snow.',
    'image': 'https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Lagopus_lagopus.jpg/800px-Lagopus_lagopus.jpg',
    'frequency': '0.5-3 kHz'
}

}


@app.route('/birds')
def birds():
    query = request.args.get('q', '').lower().strip()
    results = []
    
    if query:
        # Search in our detailed data
        for key, details in BIRD_DETAILS.items():
            if query in key or query in details['name'].lower() or query in details['scientific_name'].lower():
                results.append(details)
    else:
        # Show all featured birds if no query
        results = list(BIRD_DETAILS.values())
        
    return render_template('birds.html', results=results, query=query)
@app.route('/dashboard')
@login_required
def dashboard():
    # Get all classifications for the current user
    user_classifications = Classification.query.filter_by(user_id=session['user_id']).order_by(Classification.timestamp.desc()).all()
    
    # Calculate some stats
    total_count = len(user_classifications)
    unique_species = len(set(c.predicted_species for c in user_classifications))
    avg_confidence = sum(c.confidence for c in user_classifications) / total_count if total_count > 0 else 0
    
    # Get species distribution for chart
    species_counts = {}
    for c in user_classifications:
        species_counts[c.predicted_species] = species_counts.get(c.predicted_species, 0) + 1
    
    return render_template('dashboard.html', 
                           classifications=user_classifications,
                           total_count=total_count,
                           unique_species=unique_species,
                           avg_confidence=round(avg_confidence, 1),
                           species_counts=species_counts)
# Run app
if __name__ == '__main__':
    app.run(debug=True, port=5000)