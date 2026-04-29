from __future__ import annotations

from django.contrib.auth import views as auth_views
from django.urls import path

from . import web_views

urlpatterns = [
    path("", web_views.home, name="home"),
    path("register/", web_views.register, name="register"),
    path(
        "login/",
        auth_views.LoginView.as_view(template_name="app/login.html"),
        name="login",
    ),
    path("logout/", web_views.logout_view, name="logout"),
    path("eeg/", web_views.eeg_upload, name="eeg_upload"),
]
