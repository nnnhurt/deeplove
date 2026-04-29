from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import PersonViewSet, health_check
from . import views

router = DefaultRouter()
router.register(r'person', PersonViewSet)
router.register(r'files', views.FileRecordViewSet, basename='file')


urlpatterns = [
    path('', include(router.urls)),
    path('health/', health_check),
    path('upload/', views.FileUploadView.as_view(), name='file-upload'),
]


