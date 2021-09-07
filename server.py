from flask import Flask, request
from flask_restx import Api, Resource

from stable_baselines import PPO2

app = Flask(__name__)
api = Api(app)


model = PPO2.load(r'./model/ConfOptimization_pretrained') # load the trained model

@api.route('/bitrate')
class BitrateSelector(Resource):
    def post(self):
        states = request.json.get('states')
        action, _states = model.predict(states)
        return {
            'action': action
        }

'''
@api.route('/hello')
class World(Resource):
    def get(self):
        return {
            'hello': 'world'
        }
'''

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9005)