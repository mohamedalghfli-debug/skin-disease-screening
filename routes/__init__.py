def register_blueprints(app):
    from routes.main import bp as main
    from routes.screening import bp as screening
    from routes.errors import bp as errors
    from routes.ai import bp as ai  # optional AI features (JSON API)
    for blueprint in (main, screening, errors, ai):
        app.register_blueprint(blueprint)
