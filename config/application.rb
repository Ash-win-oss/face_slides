require_relative "boot"
require "rails"
require "action_controller/railtie"
require "action_view/railtie"
Bundler.require(*Rails.groups)

module FaceSlides
  class Application < Rails::Application
    config.load_defaults 7.1
    config.secret_key_base = "slides-dev-only" # no sessions or forms are used
  end
end
